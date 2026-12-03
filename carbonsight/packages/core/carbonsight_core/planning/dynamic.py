"""Dynamic scheduler: single-step decisions and full simulation loop."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timedelta
from functools import partial

from carbonsight_core.estimator.pricing import estimate_job_cost
from carbonsight_core.models import JobSpec
from carbonsight_core.planning.survival import (
    DEFAULT_BUCKET_HOURS,
    NelsonAalenModel,
    SpotObservation,
    VirtualInstanceTracker,
    refresh_hybrid_priors,
    replay_observations,
)
from carbonsight_core.planning.types import (
    DynamicEventType,
    DynamicPlanEvent,
    DynamicPlanResult,
    JobMode,
    JobRuntimeState,
    PlanConstraints,
    RegionPlanInput,
    SchedulerCandidate,
    SchedulerDecision,
)
from carbonsight_core.planning.utility import (
    calc_utility,
    carbon_rate_kg_per_hr,
    deadline_pressure,
    estimate_window_carbon_kg,
    parse_forecast_utc,
    progress_value,
)


def safety_net_triggered(
    state: JobRuntimeState,
    constraints: PlanConstraints,
) -> bool:
    """SkyNomad Safety Net: slack < remaining work + 2*cold_start."""
    remaining_work = max(0.0, state.total_work_hours - state.progress_hours)
    remaining_time = (constraints.deadline_utc - state.now_utc).total_seconds() / 3600.0
    slack = remaining_time - remaining_work
    return slack < 2.0 * constraints.cold_start_hours


def _moer_at_time(forecast_points: list[dict], at: datetime) -> float:
    """MOER at ``at`` from chronologically sorted forecast points."""
    if not forecast_points:
        return 400.0
    chosen = forecast_points[0]
    for p in forecast_points:
        t = parse_forecast_utc(p["point_time"])
        if t <= at:
            chosen = p
        else:
            break
    return float(chosen.get("value", 400.0))


def _scheduler_utility(
    candidate: SchedulerCandidate,
    v_t: float,
    constraints: PlanConstraints,
) -> float:
    return calc_utility(
        v_t,
        candidate.cost_rate_usd_per_hr,
        candidate.carbon_rate_kg_per_hr,
        candidate.mode,
        expected_lifetime_hours=candidate.expected_lifetime_hours,
        cold_start_hours=constraints.cold_start_hours,
        migration_usd=candidate.migration_usd,
        lambda_co2_usd_per_kg=constraints.lambda_co2_usd_per_kg,
    )


def _scheduler_candidate_for_region(
    job: JobSpec,
    constraints: PlanConstraints,
    region: RegionPlanInput,
    trackers: dict[str, VirtualInstanceTracker],
    now_utc: datetime,
    checkpoint_region: str,
    region_code: str,
    mode: JobMode,
) -> SchedulerCandidate | None:
    """Build one scheduler candidate without enumerating all regions/modes."""
    if region.cloud_region != region_code:
        return None
    moer = _moer_at_time(region.forecast_points, now_utc)
    carb_rate = carbon_rate_kg_per_hr(job, moer)
    migration = _migration_cost(constraints, checkpoint_region, region.cloud_region)
    use_spot = mode == JobMode.SPOT
    cost_rate = estimate_job_cost(
        job.gpu_type, job.gpu_count, 1.0, region.cloud_region, use_spot=use_spot,
    ).usd
    lifetime = (
        trackers[region.cloud_region].predict_lifetime_hours(now_utc)
        if use_spot
        else max(job.duration_hours, 1.0)
    )
    return SchedulerCandidate(
        region=region.cloud_region,
        mode=mode,
        cost_rate_usd_per_hr=cost_rate,
        carbon_rate_kg_per_hr=carb_rate,
        migration_usd=migration,
        expected_lifetime_hours=lifetime,
    )


def _migration_cost(
    constraints: PlanConstraints,
    from_region: str,
    to_region: str,
) -> float:
    if not from_region or from_region == to_region:
        return 0.0
    return constraints.migration_cost_usd.get((from_region, to_region), 0.0)


def _cheapest_ondemand_rate(regions: list[RegionPlanInput], job: JobSpec) -> float:
    rates = [
        estimate_job_cost(job.gpu_type, job.gpu_count, 1.0, r.cloud_region, use_spot=False).usd
        for r in regions
    ]
    return min(rates) if rates else 0.0


def _build_scheduler_candidates(
    job: JobSpec,
    constraints: PlanConstraints,
    regions: list[RegionPlanInput],
    trackers: dict[str, VirtualInstanceTracker],
    now_utc: datetime,
    checkpoint_region: str,
) -> list[SchedulerCandidate]:
    candidates: list[SchedulerCandidate] = []
    for region in regions:
        moer = _moer_at_time(region.forecast_points, now_utc)
        carb_rate = carbon_rate_kg_per_hr(job, moer)
        migration = _migration_cost(constraints, checkpoint_region, region.cloud_region)
        spot_cost = estimate_job_cost(
            job.gpu_type, job.gpu_count, 1.0, region.cloud_region, use_spot=True,
        ).usd
        od_cost = estimate_job_cost(
            job.gpu_type, job.gpu_count, 1.0, region.cloud_region, use_spot=False,
        ).usd
        lifetime = trackers[region.cloud_region].predict_lifetime_hours(now_utc)
        if constraints.allow_spot:
            candidates.append(
                SchedulerCandidate(
                    region=region.cloud_region,
                    mode=JobMode.SPOT,
                    cost_rate_usd_per_hr=spot_cost,
                    carbon_rate_kg_per_hr=carb_rate,
                    migration_usd=migration,
                    expected_lifetime_hours=lifetime,
                )
            )
        candidates.append(
            SchedulerCandidate(
                region=region.cloud_region,
                mode=JobMode.ON_DEMAND,
                cost_rate_usd_per_hr=od_cost,
                carbon_rate_kg_per_hr=carb_rate,
                migration_usd=migration,
                expected_lifetime_hours=max(job.duration_hours, 1.0),
            )
        )
    return candidates


def _current_utility(
    state: JobRuntimeState,
    constraints: PlanConstraints,
    candidate: SchedulerCandidate,
    progress_val: float,
) -> float:
    if state.mode == JobMode.IDLE:
        return 0.0
    return calc_utility(
        progress_val,
        candidate.cost_rate_usd_per_hr,
        candidate.carbon_rate_kg_per_hr,
        state.mode,
        expected_lifetime_hours=candidate.expected_lifetime_hours,
        cold_start_hours=constraints.cold_start_hours,
        migration_usd=0.0,
        lambda_co2_usd_per_kg=constraints.lambda_co2_usd_per_kg,
    )


def _fallback_ondemand_cost(
    state: JobRuntimeState,
    constraints: PlanConstraints,
    candidate: SchedulerCandidate,
    remaining_work_hours: float,
) -> float:
    finish_hours = remaining_work_hours + constraints.cold_start_hours
    compute = candidate.cost_rate_usd_per_hr * finish_hours
    carbon = (
        constraints.lambda_co2_usd_per_kg
        * candidate.carbon_rate_kg_per_hr
        * finish_hours
    )
    return compute + candidate.migration_usd + carbon


def pick_next_state(
    state: JobRuntimeState,
    constraints: PlanConstraints,
    candidates: list[SchedulerCandidate],
    *,
    c_od_min: float,
    spot_regions: Sequence[str] | None = None,
) -> SchedulerDecision:
    """One scheduling step: Safety Net forces on-demand fallback, else pick best utility > current."""
    remaining_work = max(0.0, state.total_work_hours - state.progress_hours)
    remaining_time = (constraints.deadline_utc - state.now_utc).total_seconds() / 3600.0
    theta = deadline_pressure(remaining_work, remaining_time)
    elapsed = (state.now_utc - constraints.now_utc).total_seconds() / 3600.0
    # theta_bar is a progress rate (work-hours per clock-hour, at most 1.0). At
    # elapsed == 0 there is no observed rate yet, so use that maximum instead of
    # total_work_hours, which is a duration and deflates v_t at the first decision.
    theta_bar = state.progress_hours / max(elapsed, 1e-9) if elapsed > 0 else 1.0
    v_t = progress_value(theta, theta_bar, c_od_min)

    should_force_ondemand = safety_net_triggered(state, constraints)
    if should_force_ondemand:
        best: SchedulerCandidate | None = None
        best_cost = float("inf")
        for c in candidates:
            if c.mode != JobMode.ON_DEMAND:
                continue
            cost = _fallback_ondemand_cost(state, constraints, c, remaining_work)
            if cost < best_cost:
                best_cost = cost
                best = c
        if best is None:
            return SchedulerDecision(
                chosen=None,
                safety_net=True,
                utility=0.0,
                reason="safety_net triggered but no on-demand candidates",
            )
        return SchedulerDecision(
            chosen=best,
            safety_net=True,
            utility=best_cost,
            reason="safety_net forced on-demand fallback",
        )

    current_candidate = SchedulerCandidate(
        region=state.region,
        mode=state.mode,
        cost_rate_usd_per_hr=0.0,
        carbon_rate_kg_per_hr=0.0,
    )
    if state.mode != JobMode.IDLE:
        for c in candidates:
            if c.region == state.region and c.mode == state.mode:
                current_candidate = c
                break
    u_current = _current_utility(state, constraints, current_candidate, v_t)

    best_cand: SchedulerCandidate | None = None
    best_u = u_current
    eligible_spot: dict[str, tuple[SchedulerCandidate, float]] = {}
    for c in candidates:
        if c.mode is JobMode.SPOT and spot_regions is not None and c.region not in spot_regions:
            continue
        u = _scheduler_utility(c, v_t, constraints)
        if c.mode is JobMode.SPOT and u > u_current:
            eligible_spot[c.region] = (c, u)
        improves_utility = u > best_u
        if improves_utility:
            best_u = u
            best_cand = c

    has_better_candidate = best_cand is not None
    if has_better_candidate:
        if best_cand.mode is JobMode.SPOT and spot_regions is not None:
            best_cand, best_u = next(eligible_spot[r] for r in spot_regions if r in eligible_spot)
        return SchedulerDecision(
            chosen=best_cand,
            safety_net=False,
            utility=best_u,
            reason="higher utility than current state",
        )

    return SchedulerDecision(
        chosen=None,
        safety_net=False,
        utility=u_current,
        reason="no candidate improves utility",
    )


def _run_ondemand_to_completion(
    state: JobRuntimeState,
    constraints: PlanConstraints,
    chosen: SchedulerCandidate,
    region_input: RegionPlanInput,
    forecast_carbon: Callable[[RegionPlanInput, datetime, datetime], float],
    events: list[DynamicPlanEvent],
    *,
    event_type: DynamicEventType = DynamicEventType.SAFETY_NET,
) -> JobRuntimeState:
    remaining = max(0.0, state.total_work_hours - state.progress_hours)
    now = state.now_utc
    cost_delta = chosen.migration_usd
    carbon_delta = 0.0
    progress = state.progress_hours

    if state.mode == JobMode.IDLE:
        # Never simulate past the deadline: cold start and work stop there, and
        # ``finalize`` reports whatever progress was made as a missed deadline.
        cold_hours = min(
            constraints.cold_start_hours,
            max((constraints.deadline_utc - now).total_seconds() / 3600.0, 0.0),
        )
        cold_end = now + timedelta(hours=cold_hours)
        cost_delta += chosen.cost_rate_usd_per_hr * cold_hours
        carbon_delta += forecast_carbon(region_input, now, cold_end)
        now = cold_end
        events.append(
            DynamicPlanEvent(
                time_utc=now,
                event_type=event_type,
                region=chosen.region,
                mode=JobMode.ON_DEMAND,
                progress_hours=progress,
                cost_usd_delta=cost_delta,
                carbon_kg_delta=carbon_delta,
                notes="launch on-demand",
            )
        )

    run_hours = min(
        remaining,
        max((constraints.deadline_utc - now).total_seconds() / 3600.0, 0.0),
    )
    completed = run_hours >= remaining
    run_end = now + timedelta(hours=run_hours)
    run_cost = chosen.cost_rate_usd_per_hr * run_hours
    run_carbon = forecast_carbon(region_input, now, run_end)
    progress += run_hours
    now = run_end
    if completed:
        events.append(
            DynamicPlanEvent(
                time_utc=now,
                event_type=DynamicEventType.COMPLETE,
                region=chosen.region,
                mode=JobMode.ON_DEMAND,
                progress_hours=progress,
                cost_usd_delta=run_cost,
                carbon_kg_delta=run_carbon,
                notes="work complete on-demand",
            )
        )
    return JobRuntimeState(
        region=chosen.region,
        mode=JobMode.IDLE,
        progress_hours=progress,
        now_utc=now,
        cumulative_cost_usd=state.cumulative_cost_usd + cost_delta + run_cost,
        cumulative_carbon_kg=state.cumulative_carbon_kg + carbon_delta + run_carbon,
        total_work_hours=state.total_work_hours,
    )


class DynamicJob:
    """
    Step-wise executor for the dynamic scheduling loop.

    Holds the loop-carried bookkeeping (``events``, per-region trackers, checkpoint
    region, spot lifetime budget, first launch) so a driver loop only needs to
    thread ``JobRuntimeState`` through the branch methods:

    - ``advance_work``: work in progress (spot or on-demand)
    - ``fallback_to_ondemand``: Safety Net forces on-demand to completion
    - ``wait_tick``: no improving action, wait one tick
    - ``launch_instance``: launch the chosen (region, mode)
    - ``finalize``: after-loop processing into a ``DynamicPlanResult``

    ``decide`` runs one scheduling decision for the idle state.

    By default the instance simulates spot lifetimes (``simulate_preemption=True``).
    A driver that observes a real cluster sets it to False and reports preemption /
    completion through ``advance_work(..., preempted=..., completed=...)``.
    """

    def __init__(
        self,
        job: JobSpec,
        constraints: PlanConstraints,
        regions: list[RegionPlanInput],
        events: list[DynamicPlanEvent],
        *,
        checkpoint_region: str | None = None,
        simulate_preemption: bool = True,
        observations: Mapping[str, Sequence[SpotObservation]] | None = None,
        on_observation: Callable[[str, SpotObservation], None] | None = None,
        lifetime_bucket_hours: float = DEFAULT_BUCKET_HOURS,
        advisor_bands: Mapping[str, int] | None = None,
    ) -> None:
        job.require_duration_estimate()
        self.completed = False
        self.forecast_coverage_complete = True
        self.simulate_preemption = simulate_preemption
        # Spot Advisor band index per region (relative weights only). None = no advisor data:
        # the legacy flat assumed prior is used.
        self.advisor_bands = advisor_bands
        self.job = job
        self.constraints = constraints
        self.regions = regions
        self.events = events
        self.region_map = {r.cloud_region: r for r in regions}
        # No blanket "available at t0" seed: an untouched tracker has no observations and
        # predicts from the labeled assumed prior until real observations arrive.
        self.trackers = {
            r.cloud_region: VirtualInstanceTracker(
                region=r.cloud_region,
                model=NelsonAalenModel(bucket_hours=lifetime_bucket_hours),
            )
            for r in regions
        }
        history = observations or {}
        for region, tracker in self.trackers.items():
            replay_observations(tracker, history.get(region, ()))
        # Attach the callback only after replay so stored history is never re-persisted.
        # The advisory simulation leaves it unset and so never writes anything.
        if on_observation is not None:
            for region, tracker in self.trackers.items():
                tracker.on_observation = partial(on_observation, region)
        self.c_od_min = _cheapest_ondemand_rate(regions, job)
        self.checkpoint = checkpoint_region or ""
        self.initial_launch: SchedulerCandidate | None = None
        self.spot_run_start: datetime | None = None
        self.spot_lifetime_budget: float = 0.0
        self._refresh_priors()

    def _refresh_priors(self) -> None:
        """Recompute hybrid regional priors from the observations seen so far (cheap)."""
        if self.advisor_bands is not None:
            refresh_hybrid_priors(self.trackers, self.advisor_bands)

    def prior_sources(self) -> dict[str, str]:
        """Per-region label of where the spot lifetime estimate comes from."""
        return {region: t.prior_source() for region, t in self.trackers.items()}

    def make_initial_state(self) -> JobRuntimeState:
        """Idle starting state at ``constraints.now_utc``."""
        return make_runtime_state(self.job, self.constraints)

    def decide(
        self, state: JobRuntimeState, *, spot_regions: Sequence[str] | None = None,
    ) -> SchedulerDecision:
        """One scheduling decision over all (region, mode) candidates."""
        self._refresh_priors()
        candidates = _build_scheduler_candidates(
            self.job,
            self.constraints,
            self.regions,
            self.trackers,
            state.now_utc,
            self.checkpoint,
        )
        if self.job.gpu_count == 0 and not safety_net_triggered(state, self.constraints):
            spot = [
                candidate for candidate in candidates if candidate.mode is JobMode.SPOT
                and (spot_regions is None or candidate.region in spot_regions)
            ]
            eligible = spot or [candidate for candidate in candidates if candidate.mode is JobMode.ON_DEMAND]
            chosen = min(eligible, key=lambda candidate: (candidate.carbon_rate_kg_per_hr, candidate.region), default=None)
            return SchedulerDecision(chosen, False, 0.0, "placement by forecast carbon for unpriced hardware")
        return pick_next_state(
            state, self.constraints, candidates, c_od_min=self.c_od_min, spot_regions=spot_regions,
        )

    def _preempt(self, state: JobRuntimeState, notes: str) -> JobRuntimeState:
        """Record a preemption and fall back to idle at the checkpoint region."""
        self.trackers[state.region].record_probe(
            state.now_utc, available=False, source="preemption"
        )
        self.events.append(
            DynamicPlanEvent(
                time_utc=state.now_utc,
                event_type=DynamicEventType.PREEMPT,
                region=state.region,
                mode=state.mode,
                progress_hours=state.progress_hours,
                cost_usd_delta=0.0,
                carbon_kg_delta=0.0,
                notes=notes,
            )
        )
        self.spot_run_start = None
        return replace(state, mode=JobMode.IDLE, region=self.checkpoint or state.region)

    def advance_work(
        self,
        state: JobRuntimeState,
        tick_hours: float,
        *,
        preempted: bool = False,
        completed: bool = False,
    ) -> JobRuntimeState:
        """
        Branch A: work is in progress (spot or on-demand); run up to one tick.

        ``preempted``: the instance was observed to be gone (real cluster); take the
        PREEMPT path. ``completed``: the job was observed to finish; clamp progress to
        the full duration after accounting for this tick, so COMPLETE fires.
        """
        job = self.job
        if preempted:
            return self._preempt(state, "spot preempted (observed)")
        self._refresh_priors()
        remaining = job.duration_hours - state.progress_hours
        region_input = self.region_map[state.region]
        candidate = _scheduler_candidate_for_region(
            job,
            self.constraints,
            region_input,
            self.trackers,
            state.now_utc,
            self.checkpoint,
            state.region,
            state.mode,
        )
        if candidate is None:
            return replace(state, mode=JobMode.IDLE)

        run_hours = min(tick_hours, remaining) if self.simulate_preemption else tick_hours
        spot_lifetime_exceeded = False
        if (
            self.simulate_preemption
            and state.mode == JobMode.SPOT
            and self.spot_run_start is not None
        ):
            # if spot, check the (deterministic, model-predicted) lifetime budget
            elapsed_spot = (state.now_utc - self.spot_run_start).total_seconds() / 3600.0
            run_hours = min(run_hours, max(self.spot_lifetime_budget - elapsed_spot, 0.0))
            spot_lifetime_exceeded = run_hours <= 1e-9
        if spot_lifetime_exceeded:
            # spot instance is gone: preempt, fall back to idle at the checkpoint region
            prior = self.trackers[state.region].prior_source()
            return self._preempt(
                state,
                f"simulated preemption (modeled lifetime, not an AWS measurement; prior: {prior})",
            )

        run_end = state.now_utc + timedelta(hours=run_hours)
        run_cost = candidate.cost_rate_usd_per_hr * run_hours
        run_carbon = self._forecast_carbon(region_input, state.now_utc, run_end)
        state = JobRuntimeState(
            region=state.region,
            mode=state.mode,
            progress_hours=state.progress_hours + run_hours,
            now_utc=run_end,
            cumulative_cost_usd=state.cumulative_cost_usd + run_cost,
            cumulative_carbon_kg=state.cumulative_carbon_kg + run_carbon,
            total_work_hours=state.total_work_hours,
        )
        if completed and state.progress_hours < job.duration_hours:
            state = replace(state, progress_hours=job.duration_hours)
        if completed or (self.simulate_preemption and state.progress_hours >= job.duration_hours):
            self.completed = True
            self.events.append(
                DynamicPlanEvent(
                    time_utc=state.now_utc,
                    event_type=DynamicEventType.COMPLETE,
                    region=state.region,
                    mode=state.mode,
                    progress_hours=state.progress_hours,
                    cost_usd_delta=run_cost,
                    carbon_kg_delta=run_carbon,
                    notes="work complete",
                )
            )
            state = replace(state, mode=JobMode.IDLE)
        return state

    def fallback_to_ondemand(
        self,
        state: JobRuntimeState,
        decision: SchedulerDecision,
        *,
        run_to_completion: bool = True,
    ) -> JobRuntimeState:
        """
        Branch B: Safety Net fired; launch on-demand.

        ``run_to_completion=True`` (simulation) also runs the remaining work in one go.
        ``run_to_completion=False`` (real cluster) only records the SAFETY_NET launch and
        returns an ON_DEMAND state; the driver observes the job until it finishes.
        """
        chosen = decision.chosen
        if chosen is None:
            raise ValueError("fallback_to_ondemand requires decision.chosen")
        if not run_to_completion:
            return self._launch(state, decision, event_type=DynamicEventType.SAFETY_NET)
        if self.initial_launch is None:
            self.initial_launch = chosen
        region_input = self.region_map[chosen.region]
        return _run_ondemand_to_completion(
            state, self.constraints, chosen, region_input, self._forecast_carbon, self.events,
        )

    def wait_tick(
        self,
        state: JobRuntimeState,
        decision: SchedulerDecision,
        tick_hours: float,
    ) -> JobRuntimeState:
        """Branch C: no candidate improves utility; wait one tick for greener or cheaper."""
        next_time = state.now_utc + timedelta(hours=tick_hours)
        self.events.append(
            DynamicPlanEvent(
                time_utc=next_time,
                event_type=DynamicEventType.IDLE,
                region=state.region,
                mode=JobMode.IDLE,
                progress_hours=state.progress_hours,
                cost_usd_delta=0.0,
                carbon_kg_delta=0.0,
                notes=decision.reason,
            )
        )
        return replace(state, now_utc=next_time)

    def launch_instance(
        self,
        state: JobRuntimeState,
        decision: SchedulerDecision,
        *,
        provisioned_at: datetime | None = None,
    ) -> JobRuntimeState:
        """Branch D: launch the chosen (region, mode); state resumes after cold start."""
        return self._launch(state, decision, event_type=DynamicEventType.LAUNCH, provisioned_at=provisioned_at)

    def _launch(
        self,
        state: JobRuntimeState,
        decision: SchedulerDecision,
        *,
        event_type: DynamicEventType,
        provisioned_at: datetime | None = None,
    ) -> JobRuntimeState:
        chosen = decision.chosen
        if chosen is None:
            raise ValueError("launch requires decision.chosen")
        constraints = self.constraints
        if self.initial_launch is None:
            self.initial_launch = chosen
        region_input = self.region_map[chosen.region]
        launch_cost = chosen.migration_usd + chosen.cost_rate_usd_per_hr * constraints.cold_start_hours
        cold_end = state.now_utc + timedelta(hours=constraints.cold_start_hours)
        cold_carbon = self._forecast_carbon(region_input, state.now_utc, cold_end)
        self.events.append(
            DynamicPlanEvent(
                time_utc=cold_end,
                event_type=event_type,
                region=chosen.region,
                mode=chosen.mode,
                progress_hours=state.progress_hours,
                cost_usd_delta=launch_cost,
                carbon_kg_delta=cold_carbon,
                notes=decision.reason,
            )
        )
        self.checkpoint = chosen.region
        is_spot = chosen.mode == JobMode.SPOT
        if is_spot:
            # Only a spot launch says anything about spot availability.
            self.trackers[chosen.region].record_probe(provisioned_at or cold_end, available=True, source="launch")
        self.spot_run_start = cold_end if is_spot else None
        self.spot_lifetime_budget = chosen.expected_lifetime_hours if is_spot else 0.0
        return JobRuntimeState(
            region=chosen.region,
            mode=chosen.mode,
            progress_hours=state.progress_hours,
            now_utc=cold_end,
            cumulative_cost_usd=state.cumulative_cost_usd + launch_cost,
            cumulative_carbon_kg=state.cumulative_carbon_kg + cold_carbon,
            total_work_hours=state.total_work_hours,
        )

    def _forecast_carbon(self, region: RegionPlanInput, start: datetime, end: datetime) -> float:
        if end <= start:
            return 0.0
        if region.forecast_period_seconds is not None and self.forecast_coverage_complete:
            try:
                carbon, _ = estimate_window_carbon_kg(
                    self.job, region.forecast_points, start, end, period_seconds=region.forecast_period_seconds,
                )
                return carbon
            except (ValueError, OverflowError):
                pass
        self.forecast_coverage_complete = False
        carbon, _ = estimate_window_carbon_kg(self.job, region.forecast_points, start, end)
        return carbon

    def finalize(self, state: JobRuntimeState) -> DynamicPlanResult:
        """After-loop processing: missed-deadline event, carbon-budget check, result.

        ``deadline_met`` is only about finishing the work in time; the carbon budget is reported
        separately in ``carbon_budget_met``.
        """
        completed = (
            state.progress_hours >= self.job.duration_hours
            if self.simulate_preemption else self.completed
        )
        deadline_met = completed and state.now_utc <= self.constraints.deadline_utc
        if not deadline_met:
            self.events.append(
                DynamicPlanEvent(
                    time_utc=state.now_utc,
                    event_type=DynamicEventType.MISSED_DEADLINE,
                    region=state.region,
                    mode=state.mode,
                    progress_hours=state.progress_hours,
                    cost_usd_delta=0.0,
                    carbon_kg_delta=0.0,
                    notes="deadline missed before work complete",
                )
            )

        budget = self.constraints.carbon_budget_kg
        carbon_budget_met = budget is None or state.cumulative_carbon_kg <= budget

        return DynamicPlanResult(
            deadline_met=deadline_met,
            carbon_budget_met=carbon_budget_met,
            events=self.events,
            initial_launch=self.initial_launch,
            final_state=state,
            total_cost_usd=state.cumulative_cost_usd,
            total_carbon_kg=state.cumulative_carbon_kg,
            forecast_coverage_complete=self.forecast_coverage_complete,
        )


def plan_dynamic_job(
    job: JobSpec,
    constraints: PlanConstraints,
    regions: list[RegionPlanInput],
    *,
    tick_hours: float = 1.0,
    checkpoint_region: str | None = None,
    observations: Mapping[str, Sequence[SpotObservation]] | None = None,
    lifetime_bucket_hours: float = DEFAULT_BUCKET_HOURS,
    advisor_bands: Mapping[str, int] | None = None,
) -> DynamicPlanResult:
    """
    Simulate greedy spot + wait + Safety Net until work completes or deadline missed.

    Returns advisory trajectory and first launch decision for CLI integration.
    Thin driver over ``DynamicJob``; a real executor loop can drive the same methods.
    Spot lifetimes come from ``observations`` (read-only history) or the labeled assumed
    prior; simulated preemptions are model output, never recorded or persisted.
    """
    job.require_duration_estimate()
    if not regions:
        empty = make_runtime_state(job, constraints)
        return DynamicPlanResult(
            deadline_met=False,
            events=[],
            initial_launch=None,
            final_state=empty,
            total_cost_usd=0.0,
            total_carbon_kg=0.0,
        )

    dyn = DynamicJob(
        job,
        constraints,
        regions,
        [],
        checkpoint_region=checkpoint_region,
        observations=observations,
        lifetime_bucket_hours=lifetime_bucket_hours,
        advisor_bands=advisor_bands,
    )
    state = dyn.make_initial_state()

    max_iters = int(
        (constraints.deadline_utc - constraints.now_utc).total_seconds() / 3600.0 / tick_hours
    ) + 1000
    iters = 0

    while (
        state.progress_hours < job.duration_hours
        and state.now_utc < constraints.deadline_utc
        and iters < max_iters
    ):
        iters += 1

        if state.mode != JobMode.IDLE:
            state = dyn.advance_work(state, tick_hours)
            continue

        decision = dyn.decide(state)

        if decision.safety_net and decision.chosen is not None:
            state = dyn.fallback_to_ondemand(state, decision)
            break

        if decision.chosen is None:
            state = dyn.wait_tick(state, decision, tick_hours)
            continue

        state = dyn.launch_instance(state, decision)

    return dyn.finalize(state)


def make_runtime_state(
    job: JobSpec,
    constraints: PlanConstraints,
    *,
    region: str = "",
    mode: JobMode = JobMode.IDLE,
    progress_hours: float = 0.0,
    now_utc: datetime | None = None,
) -> JobRuntimeState:
    """Helper to build JobRuntimeState from a JobSpec."""
    return JobRuntimeState(
        region=region,
        mode=mode,
        progress_hours=progress_hours,
        now_utc=now_utc or constraints.now_utc,
        total_work_hours=job.duration_hours,
    )
