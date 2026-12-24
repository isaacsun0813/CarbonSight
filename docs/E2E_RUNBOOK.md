# Live end-to-end test runbook

This runbook checks CarbonSight against real AWS, WattTime and SkyPilot before a release. You run it by hand, on a **personal AWS account**.

> **Stop. Confirm the AWS account ID before anything else (step 4).** A laptop with work AWS profiles can launch into an employer's account. SkyPilot also copies the login files of **every** cloud it finds, enabled or not, to the machines it launches: AWS, Google Cloud, Azure, Kubernetes, Hugging Face and others. So run everything from a [new macOS user account](#a-clean-macos-account) with no work logins.

Nothing here has been run against real services. Outputs marked "expected, not yet seen" come from reading the code. CarbonSight flags were checked against `--help`, and SkyPilot commands against the 0.15.0 source.

**Rules**

- Run the stages in order. At the first failure, save the output, then go to [Teardown](#teardown).
- One GPU machine at a time. At most 2 hours of GPU time in total. Stop at an estimated $15.
- Budget: $25. **AWS has no hard spending cap.** Budget alerts arrive hours late and stop nothing. Your real cap is these limits plus teardown.
- Do not close the laptop or walk away while a machine is up.

## What it costs

GPU prices are `g4dn.xlarge` (one T4) on-demand from the packaged `gpu_prices.json`, dated 2026-12-24: $0.526/h in `us-east-1` and `us-west-2`, $0.631/h in `us-west-1`. Spot is estimated at 35% of that. Other prices are list prices from memory, so check them on the AWS pricing pages.

| Stage | What bills | Estimate |
|-------|-----------|----------|
| 1, 2 | Nothing | $0 |
| 3 smoke | GPU, about 10 min | $0.15 |
| 4 on-demand | GPU, about 30 min | $0.35 |
| 5 managed Spot | Spot GPU about 30 min, jobs controller, one Fault Injection Service action | under $1 |
| 6 deadlines | GPU, about 1 h | under $1 |
| Jobs controller | `m6i.xlarge` or similar, about $0.19/h, until it is torn down | $0.20 per hour it is up |
| Disks, public IP, S3 | While machines exist; S3 until you delete it | under $1 |

The total should be under $5. The jobs controller is the easiest thing to forget: a stopped controller still bills for its disk.

## Before you start

You need a Mac you can administer and a personal AWS account.

### A clean macOS account

1. In your usual account, pack the release candidate, with it checked out:

   ```bash
   git bundle create /Users/Shared/carbonsight.bundle HEAD
   ```

2. In **System Settings → Users & Groups**, add a user, for example `carbonsight`. Do not sign it in to an Apple Account or copy anything else into it.

3. If `sky` is installed in your usual account and none of your work jobs need it, run `sky api stop` there, because logging out may not stop its server. Then **log out** of your usual account. Do not use fast user switching: a SkyPilot API server left running there would answer this account's `sky` commands, using that account's files.

4. In the new account, install the tools. The installers ask for an administrator password:

   - Git: `xcode-select --install`
   - Python 3.11 or later: the installer from [python.org](https://www.python.org/downloads/macos/)
   - AWS CLI v2: AWS's [macOS installer](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html)

5. Open a new terminal and clone the release candidate:

   ```bash
   python3 --version
   aws --version
   git clone /Users/Shared/carbonsight.bundle ~/CarbonSight
   ```

   Good: Python is 3.11 or later and the AWS CLI is version 2.

Do the rest of this runbook in the new account, and never sign it in to a work service.

### Set up the test

1. In the AWS web console, signed in to your **personal** account, open the account menu (top right). Write the 12-digit account ID on paper.

2. In IAM, create a user `carbonsight-e2e` with the `AdministratorAccess` policy, and create an access key for it. You delete the user at teardown.

3. Make a working folder with a credentials file that holds only this key:

   ```bash
   mkdir -p ~/carbonsight-e2e && cd ~/carbonsight-e2e
   (umask 077; nano aws-credentials)
   ```

   Contents:

   ```ini
   [default]
   aws_access_key_id = <key id>
   aws_secret_access_key = <secret key>
   region = us-east-1
   ```

   Then create `env.sh` in the same folder. Replace `<account id>` with the number from step 1:

   ```bash
   cat > env.sh <<'EOF'
   unset AWS_PROFILE AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN AWS_REGION AWS_DEFAULT_REGION
   unset KUBECONFIG GOOGLE_APPLICATION_CREDENTIALS HF_TOKEN HUGGING_FACE_HUB_TOKEN
   unset OCI_CONFIG MODAL_CONFIG_PATH XDG_CONFIG_HOME
   E2E=$HOME/carbonsight-e2e
   export ACCOUNT=<account id>
   export AWS_CONFIG_FILE=$E2E/aws-credentials AWS_SHARED_CREDENTIALS_FILE=$E2E/aws-credentials
   export SKYPILOT_GLOBAL_CONFIG=$E2E/sky-config.yaml
   export CARBONSIGHT_CONFIG=$E2E/carbonsight.toml CARBONSIGHT_DB=$E2E/runs.db
   [ -f $E2E/venv/bin/activate ] && . $E2E/venv/bin/activate
   cd $E2E
   EOF
   touch sky-config.yaml
   grep -s AWS_ ~/.env
   ```

   Good: the last command prints nothing. CarbonSight reads `.env` files, so remove any AWS lines it shows. **Run `source ~/carbonsight-e2e/env.sh` in every new terminal.**

4. Confirm the account:

   ```bash
   source ~/carbonsight-e2e/env.sh
   aws sts get-caller-identity --query Account --output text
   echo $ACCOUNT
   ```

   Good: both numbers match the one on paper. **If not, stop.**

5. Create the budget alarm. Replace `<your email>`:

   ```bash
   cat > budget.json <<'EOF'
   {"BudgetName": "carbonsight-e2e", "BudgetType": "COST", "TimeUnit": "MONTHLY",
    "BudgetLimit": {"Amount": "25", "Unit": "USD"}, "CostTypes": {"IncludeCredit": false}}
   EOF
   python3 - <<'EOF' > alerts.json
   import json
   print(json.dumps([{"Notification": {"NotificationType": "ACTUAL", "ComparisonOperator": "GREATER_THAN",
                                       "Threshold": t, "ThresholdType": "PERCENTAGE"},
                      "Subscribers": [{"SubscriptionType": "EMAIL", "Address": "<your email>"}]}
                     for t in (50, 80, 100)]))
   EOF
   aws budgets create-budget --account-id $ACCOUNT --budget file://budget.json \
     --notifications-with-subscribers file://alerts.json
   aws budgets describe-budgets --account-id $ACCOUNT --query 'Budgets[].BudgetName'
   ```

   Good: the list includes `carbonsight-e2e`. Cost: $0. If AWS denies access, create the same budget in the console under **Billing → Budgets**.

6. Build the wheel and install it in a clean environment:

   ```bash
   cd ~/CarbonSight
   python3 -m venv ~/carbonsight-e2e/venv
   ~/carbonsight-e2e/venv/bin/pip install build
   ~/carbonsight-e2e/venv/bin/python -m build --wheel --outdir ~/carbonsight-e2e/dist carbonsight
   mkdir -p ~/carbonsight-e2e/job
   cp examples/skypilot/train_stub.py examples/skypilot/requirements.txt ~/carbonsight-e2e/job/
   source ~/carbonsight-e2e/env.sh
   pip install "$(ls dist/*.whl)[launch]" "skypilot[aws]==0.15.0"
   carbonsight --version
   sky --version
   ```

   Good: both print a version, and SkyPilot's is `0.15.0`.

7. Make sure SkyPilot is local, empty and on your account:

   ```bash
   sky api stop
   sky api info
   sky status
   sky check aws -v
   ```

   Good (expected, not yet seen): the API server address is on `127.0.0.1`, there are no clusters and no managed jobs, and AWS is enabled with your account ID. **If you see any cluster or job, or another account, stop.** It may belong to work, and teardown uses `--all`.

8. Save your WattTime login. You need your own [WattTime](https://watttime.org/) account with forecasts for at least two AWS regions. A free account may cover only one grid.

   ```bash
   carbonsight setup
   carbonsight setup --check --json
   ```

   Good: `"ok": true`, and `rankings`, `aws` and `skypilot` are `ok`.

9. Create the job files:

   ```bash
   cat > job/train.yaml <<'EOF'
   name: carbonsight-e2e
   workdir: .
   duration: 1h
   resources:
     infra: aws
     accelerators: T4:1
     cpus: 4
     memory: 16
   setup: |
     pip install -r requirements.txt
   run: |
     python -u train_stub.py --epochs 1000000 --max-minutes 15 --require-cuda
   EOF
   sed 's/^duration: 1h/duration: 72h/' job/train.yaml > job/long72.yaml
   sed 's/^duration: 1h/duration: 80h/' job/train.yaml > job/long80.yaml
   cat > lateness.py <<'EOF'
   import sys
   from datetime import UTC, datetime
   from carbonsight_core.watttime import WattTimeClient

   now = datetime.now(UTC)
   forecast = WattTimeClient().get_forecast(sys.argv[1], horizon_hours=2)
   data = forecast["data"]
   first = datetime.fromisoformat(data[0]["point_time"])
   issued = datetime.fromisoformat((forecast.get("meta") or {}).get("generated_at") or forecast["generated_at"])
   moer = sum(point["value"] for point in data[:12]) / 12
   print(f"{now:%H:%M:%S} UTC: forecast is {(now - issued).total_seconds() / 60:.1f} min old, "
         f"starts {(first - now).total_seconds() / 60:+.1f} min from now; "
         f"1 h hand estimate {moer * 0.000168124:.4f} kg")
   EOF
   ```

10. Pick two regions that have carbon data:

    ```bash
    carbonsight advise --yaml job/train.yaml --no-spot --max-cost-premium 10
    ```

    Good: a table of at least two regions. Choose two, preferably cheap ones such as `us-west-1` and `us-west-2`, and add them to `env.sh`:

    ```bash
    echo 'export REGION_A=us-west-2 REGION_B=us-west-1' >> env.sh
    source env.sh
    ```

    Note each region's WattTime grid: `us-west-1` = `CAISO_NORTH`, `us-west-2` = `PACW`, `us-east-1` = `PJM_DC`, `us-east-2` = `PJM_EASTERN_OH`. For other regions, run `carbonsight mappings validate --json`.

11. Request quota in both regions: 4 vCPUs each of G On-Demand and G Spot, and Standard On-Demand in `REGION_A` for the jobs controller. **This can take days.**

    ```bash
    for r in $REGION_A $REGION_B; do
      for code in L-DB2E81BA L-3819A6DF L-1216C47A; do
        echo "$r $code $(aws service-quotas get-service-quota --service-code ec2 \
          --quota-code $code --region $r --query Quota.Value --output text)"
      done
    done
    ```

    For each value below 4, request 4:

    ```bash
    aws service-quotas request-service-quota-increase --service-code ec2 \
      --quota-code <code> --desired-value 4 --region <region>
    ```

    Good: rerunning the loop shows 4 or more in every line you need. Cost: $0. Leave G quotas at zero in other regions, so CarbonSight cannot pick them.

12. Put the jobs controller in a known region, and have it delete itself after 10 idle minutes:

    ```bash
    cat > sky-config.yaml <<EOF
    jobs:
      controller:
        resources:
          infra: aws/$REGION_A
          cpus: 4
          memory: 16
          autostop:
            idle_minutes: 10
            down: true
    EOF
    sky api stop
    ```

## Stage 1: read-only checks

Purpose: prove that the installed package ranks and prices correctly. Cost: $0. To stop: `Ctrl-C`.

1. Mapping check:

   ```bash
   carbonsight mappings validate --strict
   ```

   Good (expected, not yet seen): no drift for your two grids. **Exit code 1 is expected** while mappings are unverified, with `BLOCKER` lines saying so. Record them.

2. Live prices, on-demand then Spot:

   ```bash
   carbonsight advise --yaml job/train.yaml --no-spot --live-pricing
   carbonsight advise --yaml job/train.yaml --spot --live-pricing
   carbonsight advise --yaml job/train.yaml --no-spot --json > advise.json
   ```

   Good: each run prints `Prices: AWS live, <date time> UTC`. **A fail** is `AWS public price list` or a `Warning: live AWS pricing failed` line.

3. Check one region's carbon by hand, right after the previous command:

   ```bash
   python lateness.py <grid of REGION_A>
   ```

   Good: the hand estimate is within 3% of `expected_co2_kg_mean` for `REGION_A` in `advise.json`. The constant is 370.65 W for one hour (the modeled power of this job) × 0.45359237 kg/lb. Write down the lateness in minutes.

4. Long jobs against an ageing forecast. This takes about 30 minutes:

   ```bash
   for i in 1 2 3 4 5 6 7; do
     python lateness.py <grid of REGION_A>
     python lateness.py <grid of REGION_B>
     carbonsight advise --yaml job/long72.yaml
     carbonsight advise --yaml job/long80.yaml
     sleep 290
   done 2>&1 | tee stage1-long.log
   ```

   Good: every time, both jobs rank your two regions, neither is skipped for missing data, and the 80 h output says hours were extrapolated. **If no printed age was over 5 minutes, record "stale forecast: not tested"**, not a pass.

5. Dry run:

   ```bash
   carbonsight run job/train.yaml --dry-run
   ```

   Good: patched YAML naming your regions, with `use_spot: true`. No `Skipping` line for a region with quota.

Result: ______

## Stage 2: SkyPilot accepts the YAML

Purpose: check the patched YAML without launching. Cost: $0. To stop: `Ctrl-C`.

```bash
carbonsight run job/train.yaml --validate-sky
```

Good (expected, not yet seen): `SkyPilot accepted the patched YAML.` Then `sky status` shows no clusters.

Result: ______

## Stage 3: smoke launch

Purpose: one real machine that runs `echo` and deletes itself. Cost: about $0.15. To stop: `sky down --all`.

**Before this first launch, check that the account holds no other logins:**

```bash
source ~/carbonsight-e2e/env.sh
ls -d ~/.aws/credentials ~/.aws/config ~/.config/gcloud ~/.kube ~/.azure \
  ~/.cache/huggingface ~/.huggingface ~/.sky/huggingface \
  ~/.cloudflare ~/.coreweave ~/.vastdata ~/.oci ~/.nebius ~/.ibm \
  ~/.config/cudo ~/.config/doctl ~/"Library/Application Support/doctl" \
  ~/.config/mithril ~/.config/vastai ~/.fluidstack ~/.hyperbolic ~/.lambda_cloud \
  ~/.modal.toml ~/.paperspace ~/.prime ~/.runpod ~/.scp ~/.seeweb_cloud \
  ~/.shadeform ~/.verda ~/.vsphere ~/.yotta 2>/dev/null
env | grep -E '^(KUBECONFIG|GOOGLE_APPLICATION_CREDENTIALS|HF_TOKEN|HUGGING_FACE_HUB_TOKEN)='
```

Good: both commands print nothing. This covers the login files SkyPilot 0.15.0 uploads. **If anything is printed, stop** and find out where it came from.

```bash
python lateness.py <grid of REGION_A>
carbonsight run job/train.yaml --no-spot --sky-smoke
```

The command still runs the `setup` step, so allow 10 minutes. It passes `--yes`, so it does not ask before launching.

Good (expected, not yet seen): the log shows `carbonsight sky-smoke ok`. Within a few minutes:

```bash
sky status --refresh
aws ec2 describe-instances --region $REGION_A --filters Name=instance-state-name,Values=pending,running,stopping,stopped \
  --query 'Reservations[].Instances[].InstanceId' --output text
aws ec2 describe-instances --region $REGION_B --filters Name=instance-state-name,Values=pending,running,stopping,stopped \
  --query 'Reservations[].Instances[].InstanceId' --output text
```

All three show nothing.

Result: ______

## Stage 4: on-demand T4

Purpose: a real training run, and a comparison of CarbonSight's numbers with SkyPilot and the bill. Cost: about $0.35. To stop: `sky down cs-<run-id>`.

**This cluster does not delete itself. It bills until you run `sky down`.**

1. Launch a 20-minute job:

   ```bash
   sed -i '' 's/--max-minutes [0-9]*/--max-minutes 20/' job/train.yaml
   python lateness.py <grid of REGION_A>
   carbonsight run job/train.yaml --no-spot 2>&1 | tee stage4.log
   ```

   SkyPilot shows the machine and price, then asks to confirm. Check for one `g4dn.xlarge` in your region. Find the cluster name `cs-<run-id>` in the `Running: sky launch ...` line.

2. When epoch lines appear, open a second terminal and set the safety net:

   ```bash
   source ~/carbonsight-e2e/env.sh
   sky autostop cs-<run-id> --idle-minutes 10 --down
   ssh cs-<run-id> 'grep -c "^\[" ~/.aws/credentials'
   ```

   Good: the last command prints `1`, so only your personal key was copied. **If it prints more, tear down now.**

3. After `done in ... min`, tear down:

   ```bash
   sky down cs-<run-id>
   sky status --refresh
   ```

   Good (expected, not yet seen): CarbonSight printed `Actual IT CO₂ estimate: ... | ... | Cost estimate: $...`, and `sky status` is empty.

4. Record the region, duration and cost from CarbonSight and from `sky cost-report`. Compare with **Billing → Bills** the next day; the bill lags by up to a day.

Result: ______

## Stage 5: managed Spot, checkpoint and interruption

Purpose: an interrupted job restarts and continues from its checkpoint. Cost: under $1, including the jobs controller. To stop: `sky jobs cancel --all`.

1. Create the bucket. It holds only checkpoints:

   ```bash
   export BUCKET=carbonsight-e2e-$ACCOUNT
   aws s3 mb s3://$BUCKET --region $REGION_A
   sed -i '' 's/--max-minutes [0-9]*/--max-minutes 15/' job/train.yaml
   ```

2. Launch, and keep this terminal open:

   ```bash
   python lateness.py <grid of REGION_A>
   carbonsight run job/train.yaml --checkpoint --checkpoint-bucket $BUCKET 2>&1 | tee stage5.log
   ```

   Note `<run-id>` from the `Checkpoints: s3://...` line.

3. Wait for a few `checkpoint saved: /ckpt/...` lines. In a second terminal:

   ```bash
   source ~/carbonsight-e2e/env.sh
   aws s3 ls s3://carbonsight-e2e-$ACCOUNT/carbonsight/<run-id>/
   sky jobs queue
   ```

   Good (expected, not yet seen): `checkpoint.pt` is listed, its time advances between two listings, and the log has no error from the save. This shows that write-then-rename works on the mounted bucket. Note the last saved epoch and the job's region.

4. In the EC2 console, in that region, open **Spot Requests**, select the request for the GPU machine (not the controller), then **Actions → Initiate interruption**. It uses Fault Injection Service and may ask to create a role.

5. Watch:

   ```bash
   aws s3 ls s3://carbonsight-e2e-$ACCOUNT/carbonsight/<run-id>/
   sky jobs queue
   sky jobs logs <job id>
   ```

   Pass, all of these:

   - `checkpoint.pt` from before the interruption is still there.
   - The job shows `RECOVERING`, then `RUNNING`. It never shows `SUCCEEDED` before training ends.
   - The new log says `resumed from ... after epoch N`, with N at least the last saved epoch you noted, and the epoch count continues from there.

6. Wait for `SUCCEEDED`, then check that no GPU machine is left:

   ```bash
   sky status --refresh
   sky jobs queue
   ```

   Only the controller may remain. After an interruption, expect the actual duration to show as unavailable.

Result: ______

## Stage 6: deadline runs

Purpose: the deadline monitor handles an interruption and a missed deadline. Cost: under $1. To stop: `Ctrl-C`, then `sky down --all`.

Add up your GPU time first. Each part takes up to 30 minutes of it. If you have used more than 1 hour, run only one part today and record the other as not run.

1. Interruption. Launch with a deadline two hours ahead:

   ```bash
   sed -i '' -e 's/^duration: .*/duration: 25m/' -e 's/--max-minutes [0-9]*/--max-minutes 15/' job/train.yaml
   python lateness.py <grid of REGION_A>
   carbonsight run job/train.yaml --checkpoint --checkpoint-bucket carbonsight-e2e-$ACCOUNT \
     --finish-by "$(date -u -v+2H +%Y-%m-%dT%H:%M:%SZ)" --idle-tick-hours 0.1 --yes 2>&1 | tee stage6a.log
   ```

   The planner may wait for a greener window first. Once a Spot machine saves a checkpoint, interrupt it as in stage 5. If it picks on-demand, you cannot interrupt it; record that.

   Good (expected, not yet seen): a second cluster `cs-<run-id>-2` launches, resumes from the checkpoint, and the run finishes. Then `sky status --refresh` shows no `cs-` cluster.

2. Missed deadline. The estimate is 10 minutes, but the job runs for 40:

   ```bash
   sed -i '' -e 's/^duration: .*/duration: 10m/' -e 's/--max-minutes [0-9]*/--max-minutes 40/' job/train.yaml
   python lateness.py <grid of REGION_A>
   carbonsight run job/train.yaml --no-spot --finish-by "$(date -u -v+30M +%Y-%m-%dT%H:%M:%SZ)" \
     --idle-tick-hours 0.1 --yes 2>&1 | tee stage6b.log
   ```

   Good (expected, not yet seen): at the deadline it prints `finish-by deadline reached before the job finished`, names the cluster, and exits. **The cluster is still running.** Tear it down now:

   ```bash
   sky down cs-<run-id>-1
   sky status --refresh
   ```

Also check `stage6a.log` and `stage6b.log` for post-run carbon reported as unavailable. Compare with the lateness you recorded.

Result: ______

## Stage 7: history, report and dashboard

Purpose: the records match what happened. Cost: $0. To stop: nothing runs in the background.

```bash
carbonsight history
carbonsight report
carbonsight dashboard
```

Good: stages 4, 5 and 6 appear with the status, region and Spot or on-demand mode you saw. The missed deadline is not `completed`. The three commands agree on the totals. Smoke and dry runs do not appear.

Result: ______

## Teardown

Do all of this after stage 7, and also after any failure. Cost: $0, and it ends the billing.

1. Confirm the account again:

   ```bash
   source ~/carbonsight-e2e/env.sh
   aws sts get-caller-identity --query Account --output text; echo $ACCOUNT
   ```

   Good: both numbers match the one on paper. **If not, stop.** The commands below delete things.

2. Cancel jobs, then delete clusters. `--all` leaves the jobs controller:

   ```bash
   sky jobs cancel --all
   sky jobs queue
   sky down --all
   sky status --refresh
   ```

   Wait until no job is running or cancelling before `sky down`.

3. If `sky status` still lists `sky-jobs-controller-...`, delete it by its full name. SkyPilot asks you to type `delete`:

   ```bash
   sky down sky-jobs-controller-<id>
   ```

4. Check **every enabled region** with AWS itself:

   ```bash
   for r in $(aws ec2 describe-regions --query 'Regions[].RegionName' --output text); do
     echo "== $r"
     aws ec2 describe-instances --region $r --output text \
       --filters Name=instance-state-name,Values=pending,running,stopping,stopped \
       --query 'Reservations[].Instances[].[InstanceId,InstanceType,State.Name]'
     aws ec2 describe-spot-instance-requests --region $r --output text \
       --filters Name=state,Values=open,active --query 'SpotInstanceRequests[].SpotInstanceRequestId'
     aws ec2 describe-volumes --region $r --output text --query 'Volumes[].[VolumeId,Size,State]'
     aws ec2 describe-addresses --region $r --output text --query 'Addresses[].PublicIp'
     aws fis list-experiment-templates --region $r --output text --query 'experimentTemplates[].id'
     aws fis list-experiments --region $r --output text \
       --query "experiments[?state.status=='running'].id"
   done
   ```

   Good: only the `==` headings. Delete anything else that this test made, in the console.

5. Delete the S3 data:

   ```bash
   aws s3 rb s3://carbonsight-e2e-$ACCOUNT --force
   aws s3 ls
   ```

   Good: no `carbonsight-e2e-` bucket and no `skypilot-` bucket. Remove a leftover SkyPilot bucket with `aws s3 rb s3://<name> --force`.

6. Look for the role Fault Injection Service used, and delete it in the IAM console:

   ```bash
   aws iam list-roles --output text \
     --query "Roles[?contains(AssumeRolePolicyDocument.Statement[].Principal.Service | to_string(@), 'fis.amazonaws.com')].RoleName"
   ```

   SkyPilot's `skypilot-v1` role and `sky-sg-` security groups cost nothing and may stay.

7. Stop SkyPilot, and remove the local secrets:

   ```bash
   sky api stop
   rm ~/carbonsight-e2e/aws-credentials ~/carbonsight-e2e/carbonsight.toml
   ```

   Then, in the AWS console, **delete the `carbonsight-e2e` IAM user** under **IAM → Users**, not only its access key. It has `AdministratorAccess`.

8. The next day, open **Billing → Bills** and **Cost Explorer**, grouped by service and region. Good: the total is a few dollars and nothing is still accruing. Check again a few days later.

9. **Delete the macOS account.** First copy out what [Record](#record) needs:

   ```bash
   mkdir -p /Users/Shared/carbonsight-records
   cp ~/carbonsight-e2e/stage*.log ~/carbonsight-e2e/advise.json /Users/Shared/carbonsight-records/
   ```

   Then log out, sign in to your usual account, and in **System Settings → Users & Groups** delete the new user and its home folder. Delete `/Users/Shared/carbonsight.bundle` too. Once the logs are saved with the release, delete `/Users/Shared/carbonsight-records`: every account on the Mac can read it.

Result: ______

## Record

Keep the logs (`stage*.log`, `advise.json`) and this table with the release.

| Item | Value |
|------|-------|
| Date, commit, wheel and SkyPilot versions | |
| Forecast lateness at each launch, minutes | |
| Unverified-mapping blockers from stage 1 | |
| Live prices named for on-demand and Spot | |
| Hand estimate against CarbonSight, % difference | |
| Stage 4: CarbonSight cost, SkyPilot cost, billed cost | |
| Total billed | |
