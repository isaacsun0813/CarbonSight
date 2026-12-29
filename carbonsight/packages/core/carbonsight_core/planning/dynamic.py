"""Dynamic scheduler: single-step decisions and full simulation loop."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timedelta
from functools import partial

from carbonsight_core.cloud.aws.prices import PriceTable, packaged_prices
from carbonsight_core.heuristics.on_demand_start import GreenestStart
from carbonsight_core.heuristics.reclaim import RECLAIM_NOTICE_HOURS, UNSAVED_WORK_HOURS
from carbonsight_core.heuristics.spot_region import GreenestCleanSpot
from carbonsight_core.models import JobSpec
from carbonsight_core.planning.constraints import filter_by_priority
from carbonsight_core.planning.static import enumerate_candidates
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
    PlanCandidate,
    PlanConstraints,
    RegionPlanInput,
    SchedulerCandidate,
    SchedulerDecision,
)
from carbonsight_core.planning.utility import (
    carbon_rate_kg_per_hr,
    forecast_window_carbon,
    move_co2_kg,
    move_hours,
    move_usd,
    parse_forecast_utc,
    priced_regions,
    startup_hours,
)


def safety_net_triggered(
    state: JobRuntimeState,
    constraints: PlanConstraints,
    *,
    transfer_hours: float = 0.0,
) -> bool:
    """SkyNomad Safety Net: slack < remaining work + 2*(cold start + data move)."""
    remaining_work = max(0.0, state.total_work_hours - state.progress_hours)
    remaining_time = (constraints.deadline_utc - state.now_utc).total_seconds() / 3600.0
    slack = remaining_time - remaining_work
    return slack < _safety_margin_hours(constraints, transfer_hours)


def _safety_margin_hours(constraints: PlanConstraints, transfer_hours: float) -> float:
    return 2.0 * (constraints.cold_start_hours + transfer_hours)


def _moer_at_time(forecast_points: list[dict], at: datetime) -> float:
    """MOER at ``at`` from chronologically sorted forecast points."""
    if not forecast_points:
        raise ValueError("no forecast points")
    chosen = forecast_points[0]
    for p in forecast_points:
        t = parse_forecast_utc(p["point_time"])
        if t <= at:
            chosen = p
        else:
            break
    return float(chosen["value"])


def _scheduler_candidate_for_region(
    job: JobSpec,
    constraints: PlanConstraints,
    region: RegionPlanInput,
    trackers: dict[str, VirtualInstanceTracker],
    now_utc: datetime,
    region_code: str,
    mode: JobMode,
    prices: PriceTable,
) -> SchedulerCandidate | None:
    """Build one scheduler candidate without enumerating all regions/modes."""
    if region.cloud_region != region_code:
        return None
    moer = _moer_at_time(region.forecast_points, now_utc)
    carb_rate = carbon_rate_kg_per_hr(job, moer)
    migration = move_usd(region)
    use_spot = mode == JobMode.SPOT
    cost_rate = prices.hourly_usd(job, region.cloud_region, use_spot=use_spot)
    if cost_rate is None:
        return None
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


def _run_ondemand_to_completion(
    state: JobRuntimeState,
    constraints: PlanConstraints,
    chosen: SchedulerCandidate,
    region_input: RegionPlanInput,
    forecast_carbon: Callable[[RegionPlanInput, datetime, datetime], float],
    events: list[DynamicPlanEvent],
    *,
    startup: float,
    move_carbon_kg: float,
    event_type: DynamicEventType = DynamicEventType.SAFETY_NET,
    notes: str = "launch on-demand",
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
            startup,
            max((constraints.deadline_utc - now).total_seconds() / 3600.0, 0.0),
        )
        cold_end = now + timedelta(hours=cold_hours)
        cost_delta += chosen.cost_rate_usd_per_hr * cold_hours
        carbon_delta += forecast_carbon(region_input, now, cold_end) + move_carbon_kg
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
                notes=notes,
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
        simulate_preemption: bool = True,
        observations: Mapping[str, Sequence[SpotObservation]] | None = None,
        on_observation: Callable[[str, SpotObservation], None] | None = None,
        lifetime_bucket_hours: float = DEFAULT_BUCKET_HOURS,
        advisor_bands: Mapping[str, int] | None = None,
        prices: PriceTable | None = None,
        normal: RegionPlanInput | None = None,
        checkpointed: bool = False,
    ) -> None:
        job.require_duration_estimate()
        self.prices = prices or packaged_prices()
        regions = priced_regions(regions, job, self.prices)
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
        # Only compared with: it is launched only if it is also in ``regions``.
        self.normal = normal
        self.checkpointed = checkpointed
        self._planned_start: PlanCandidate | None = None
        self.checkpoint = ""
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
        """One scheduling decision for an idle job.

        ``spot_regions``: the Spot regions still worth trying, in preference order; None means all.
        """
        self._refresh_priors()
        if safety_net_triggered(state, self.constraints, transfer_hours=self._shortest_move()):
            return self._safety_net_decision(state)
        if not self.constraints.allow_spot:
            return self._planned_on_demand(state)
        if not self._spot_regions_in_time(state):
            reason = "no time left to recover if Spot is reclaimed"
            if not self.constraints.spot_within_cost:
                reason = "no Spot region costs less than full price"
            elif not self.checkpointed:
                reason += "; --checkpoint keeps progress"
            return self._greenest_on_demand(state, reason)
        region = self._spot_choice(state, spot_regions)
        if region is not None:
            return self._decision_for(
                state, region, JobMode.SPOT, "greenest Spot region no dirtier than the normal one",
            )
        return SchedulerDecision(None, False, "waiting for Spot", wait_until=self._latest_start(state))

    def _shortest_move(self) -> float:
        return min(map(move_hours, self.regions), default=0.0)

    def _latest_start(self, state: JobRuntimeState) -> datetime:
        """The last moment to launch before the safety net fires."""
        remaining = state.total_work_hours - state.progress_hours
        margin = _safety_margin_hours(self.constraints, self._shortest_move())
        return self.constraints.deadline_utc - timedelta(hours=remaining + margin)

    def _spot_regions_in_time(self, state: JobRuntimeState) -> list[RegionPlanInput]:
        """Regions with a Spot price where a reclaim would still leave time to finish.

        The worst reclaim is just before the end: it is noticed, the job starts up and copies its
        data again, and redoes the unsaved work, which without checkpoints is all of it.
        """
        if not self.constraints.spot_within_cost:
            return []
        remaining = state.total_work_hours - state.progress_hours
        time_left = (self.constraints.deadline_utc - state.now_utc).total_seconds() / 3600.0
        redo = UNSAVED_WORK_HOURS if self.checkpointed else state.total_work_hours
        return [
            r for r in self._regions_in_time(state)
            if self.prices.hourly_usd(self.job, r.cloud_region, use_spot=True) is not None
            and 2.0 * startup_hours(self.constraints, r) + remaining + redo + RECLAIM_NOTICE_HOURS <= time_left
        ]

    def _spot_choice(
        self, state: JobRuntimeState, spot_regions: Sequence[str] | None,
    ) -> str | None:
        eligible = {r.cloud_region: r for r in self._spot_regions_in_time(state)}
        order = eligible if spot_regions is None else [r for r in spot_regions if r in eligible]
        options = [(code, self._co2_if_started(state, eligible[code])) for code in order]
        normal_co2 = None if self.normal is None else self._co2_if_started(state, self.normal)
        return GreenestCleanSpot().choose(options, normal_co2)

    def _co2_if_started(self, state: JobRuntimeState, region: RegionPlanInput) -> float | None:
        """Forecast CO2 of the remaining work started now in ``region``, data move included."""
        move_kg = move_co2_kg(region)
        if move_kg is None:
            return None
        remaining = state.total_work_hours - state.progress_hours
        end = state.now_utc + timedelta(hours=startup_hours(self.constraints, region) + remaining)
        try:
            carbon, _, _ = forecast_window_carbon(self.job, region, state.now_utc, end)
        except ValueError:
            return None
        return carbon + move_kg

    def _decision_for(
        self, state: JobRuntimeState, region: str, mode: JobMode, reason: str, *, safety_net: bool = False,
    ) -> SchedulerDecision:
        chosen = _scheduler_candidate_for_region(
            self.job, self.constraints, self.region_map[region], self.trackers,
            state.now_utc, region, mode, self.prices,
        )
        return SchedulerDecision(chosen, safety_net, reason)

    def _greenest_on_demand(self, state: JobRuntimeState, reason: str) -> SchedulerDecision:
        """On-demand from now until the job is done."""
        best = GreenestStart().choose(self._on_demand_options(state, [state.now_utc]), state.now_utc)
        if best is None:
            return SchedulerDecision(None, True, "no on-demand candidates")
        return self._decision_for(state, best.cloud_region, JobMode.ON_DEMAND, reason, safety_net=True)

    def _planned_on_demand(self, state: JobRuntimeState) -> SchedulerDecision:
        """On-demand only: pick the greenest region and hour once, then wait for it."""
        if self._planned_start is None:
            # Stays clear of the safety net, which would otherwise fire on a late wake-up.
            last = self._latest_start(state) - timedelta(minutes=5)
            starts = [state.now_utc]
            while starts[-1] + timedelta(hours=1) <= last:
                starts.append(starts[-1] + timedelta(hours=1))
            self._planned_start = GreenestStart().choose(
                self._on_demand_options(state, starts), state.now_utc,
            )
        planned = self._planned_start
        if planned is None:
            return SchedulerDecision(None, False, "no on-demand candidates")
        if planned.start_utc > state.now_utc:
            return SchedulerDecision(
                None, False, "waiting for the greenest start", wait_until=planned.start_utc,
            )
        return self._decision_for(
            state, planned.cloud_region, JobMode.ON_DEMAND, "greenest on-demand region and start",
        )

    def _regions_in_time(self, state: JobRuntimeState) -> list[RegionPlanInput]:
        """The regions where a launch now, data move included, can still meet the deadline."""
        remaining = state.total_work_hours - state.progress_hours
        time_left = (self.constraints.deadline_utc - state.now_utc).total_seconds() / 3600.0
        return [r for r in self.regions if startup_hours(self.constraints, r) + remaining <= time_left]

    def _on_demand_options(
        self, state: JobRuntimeState, starts: Sequence[datetime],
    ) -> list[PlanCandidate]:
        """On-demand ways to finish the remaining work within the deadline and cost limits.

        If none meets the deadline, the ones that finish first.
        """
        remaining = max(0.0, state.total_work_hours - state.progress_hours)
        constraints = replace(self.constraints, allow_spot=False, carbon_budget_kg=None)
        candidates = enumerate_candidates(
            self.job.model_copy(update={"duration_hours": remaining}),
            constraints, self.regions, starts=starts, prices=self.prices,
        )
        feasible, _ = filter_by_priority(candidates, constraints)
        if feasible or not candidates:
            return feasible
        earliest = min(c.finish_utc for c in candidates)
        return [c for c in candidates if c.finish_utc == earliest]

    def _safety_net_decision(self, state: JobRuntimeState) -> SchedulerDecision:
        return self._greenest_on_demand(
            state, "too little spare time left to do anything but run on-demand",
        )

    def _move_carbon_kg(self, region: RegionPlanInput) -> float:
        kg = move_co2_kg(region)
        if kg is None:
            self.forecast_coverage_complete = False
            return 0.0
        return kg

    def _preempt(
        self, state: JobRuntimeState, notes: str, *, saved_hours: float | None = None,
    ) -> JobRuntimeState:
        """Record a preemption and fall back to idle, losing the unsaved work (all of it without checkpoints)."""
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
        if not self.checkpointed:
            kept = 0.0
        elif saved_hours is not None:
            kept = saved_hours
        else:
            kept = max(0.0, state.progress_hours - UNSAVED_WORK_HOURS)
        return replace(state, mode=JobMode.IDLE, region=self.checkpoint or state.region, progress_hours=kept)

    def advance_work(
        self,
        state: JobRuntimeState,
        tick_hours: float,
        *,
        preempted: bool = False,
        completed: bool = False,
        saved_hours: float | None = None,
    ) -> JobRuntimeState:
        """
        Branch A: work is in progress (spot or on-demand); run up to one tick.

        ``preempted``: the instance was observed to be gone (real cluster); take the
        PREEMPT path. ``completed``: the job was observed to finish; clamp progress to
        the full duration after accounting for this tick, so COMPLETE fires.
        ``saved_hours``: the progress the last checkpoint holds, if known, for a preemption.
        """
        job = self.job
        if preempted:
            return self._preempt(state, "spot preempted (observed)", saved_hours=saved_hours)
        self._refresh_priors()
        remaining = job.duration_hours - state.progress_hours
        region_input = self.region_map[state.region]
        candidate = _scheduler_candidate_for_region(
            job,
            self.constraints,
            region_input,
            self.trackers,
            state.now_utc,
            state.region,
            state.mode,
            self.prices,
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
            startup=startup_hours(self.constraints, region_input),
            move_carbon_kg=self._move_carbon_kg(region_input),
            notes=decision.reason,
        )

    def wait_tick(
        self,
        state: JobRuntimeState,
        decision: SchedulerDecision,
        tick_hours: float,
    ) -> JobRuntimeState:
        """Branch C: nothing to launch yet; wait one tick, or less if ``wait_until`` is sooner."""
        next_time = state.now_utc + timedelta(hours=tick_hours)
        if decision.wait_until is not None and state.now_utc < decision.wait_until:
            next_time = min(next_time, decision.wait_until)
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
        startup = startup_hours(constraints, region_input)
        launch_cost = chosen.migration_usd + chosen.cost_rate_usd_per_hr * startup
        cold_end = state.now_utc + timedelta(hours=startup)
        cold_carbon = (
            self._forecast_carbon(region_input, state.now_utc, cold_end)
            + self._move_carbon_kg(region_input)
        )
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
        try:
            carbon, _, complete = forecast_window_carbon(self.job, region, start, end)
        except ValueError:
            # A short poll can end before the first sample. Monitoring must go on,
            # and the incomplete flag keeps the total from being reported.
            carbon, complete = 0.0, False
        self.forecast_coverage_complete &= complete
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
        carbon_budget_met = budget is None or (
            self.forecast_coverage_complete and state.cumulative_carbon_kg <= budget
        )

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
    observations: Mapping[str, Sequence[SpotObservation]] | None = None,
    lifetime_bucket_hours: float = DEFAULT_BUCKET_HOURS,
    advisor_bands: Mapping[str, int] | None = None,
    prices: PriceTable | None = None,
    normal: RegionPlanInput | None = None,
    checkpointed: bool = False,
) -> DynamicPlanResult:
    """
    Simulate Spot + wait + even pace + Safety Net until work completes or deadline missed.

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
        observations=observations,
        lifetime_bucket_hours=lifetime_bucket_hours,
        advisor_bands=advisor_bands,
        prices=prices,
        normal=normal,
        checkpointed=checkpointed,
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
