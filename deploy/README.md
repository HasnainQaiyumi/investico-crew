# Running the crew

The same code runs on every host. Only one host ticks at a time: each tick takes a lease in the database
(`crew/lock.json`), and a second host that finds it taken simply waits for its next turn. So you can run GitHub and Oracle
together; the work is never done twice.

## GitHub Actions (free in a public repository)

1. Put this code in a **public** repository (public repositories get free Actions minutes).
2. In the repository: **Settings → Secrets and variables → Actions → New repository secret**, add:
   - `INVESTICO_TURSO_URL`: the database address, for example `libsql://your-database.turso.io`
   - `INVESTICO_TURSO_TOKEN`: the database token
   - optional `MONEY_SUMMARY_URL` and `MONEY_AGENT_TOKEN`: the Money section's summary link (https) and its token (32+ characters),
     if you want the crew to read fresh numbers itself
3. **Actions** tab → enable workflows if GitHub asks. The `crew` workflow then runs every 15 minutes (GitHub often starts
   scheduled jobs late; that is fine). To run it at once: Actions → crew → Run workflow (optionally name one agent to force).
   The `forecast` workflow (the learned spending forecaster) runs once a day at 02:17 UTC with the same two database secrets;
   it installs its own packages (CPU-only torch, a few minutes of a public runner) and caches only the model weights.

4. Optional, **run the money agents as soon as new transactions arrive** (instead of waiting up to an hour). The tracker does
   this by itself when it has two settings in its own Vercel project (Settings → Environment Variables): `CREW_REPO` (this
   repository, `owner/name`) and `CREW_DISPATCH_TOKEN`. Without them nothing happens and the schedule carries on as before. It
   calls GitHub at most once every 10 minutes, after new rows (an SMS or a sync that added transactions). Make the token:
   - GitHub → your picture → **Settings → Developer settings → Personal access tokens → Fine-grained tokens → Generate new token**.
   - Name it `crew dispatch`, an expiry of a year (put a reminder in your calendar), **Repository access: Only select repositories**
     → this repository only.
   - **Repository permissions → Actions: Read and write**. Nothing else (Metadata: read-only is added by GitHub on its own).
   - Copy it once into the tracker's `CREW_DISPATCH_TOKEN`, then redeploy the tracker.
   An Actions-only token works with the workflow endpoint, so that is the one the tracker should call:
   `POST https://api.github.com/repos/<owner>/<name>/actions/workflows/crew.yml/dispatches` with
   `{"ref": "main", "inputs": {"early": "money"}}`. The workflow also accepts a `repository_dispatch` of type `money-changed`
   (`POST /repos/<owner>/<name>/dispatches`), and both do the same, but GitHub lets a fine-grained token call that one only with
   **Contents: Read and write**, which can also push code to this repository, and code on `main` runs with the database
   secrets. So do not give the dispatch token Contents write; use the workflow endpoint with Actions only. (An Actions token can
   start, cancel and re-run this repository's workflows and read their public logs; it cannot change the code or read the
   secrets.) Each run takes its turn behind the others (one `crew` run at a time), and the lease keeps it from doubling a tick
   on Oracle.

Things to know:
- **The logs are public.** The crew prints only agent names, durations, counts and short codes. Never add a `print` of
  anything read from the database.
- Secrets are never shown in logs; GitHub also masks them.
- Without the two database secrets the job prints one line and stops (so a fork does nothing).
- GitHub switches off scheduled workflows after 60 days without a commit. Once a month the supervisor says so, and a separate
  small job (the only one with write access; it gets no database secrets and runs no crew code) commits today's date to
  `.keepalive`, which keeps the schedule on. The tick itself runs with read-only access and no GitHub token on disk.

## Oracle Cloud "Always Free" VM (runs all the time)

1. Create an Oracle Cloud account (it asks for a card to check who you are; Always Free resources are not charged).
2. **Compute → Instances → Create instance**:
   - Image: **Ubuntu** (22.04 or 24.04). Shape: **Ampere (VM.Standard.A1.Flex)**, up to 4 cores and 24 GB stay free.
   - Add your SSH key.
   - **Show advanced options → Initialization script**: paste `deploy/oracle/cloud-init.yaml` after changing
     `https://github.com/HasnainQaiyumi/investico-crew.git` to this repository's address.
3. No inbound port has to be opened: the crew only calls out (the database, the optional money summary link, and once a week
   the market agent's public, keyless downloads from Yahoo's chart API and FRED).
4. When it is up: `ssh ubuntu@<the VM's address>`, then
   ```
   sudo nano /etc/crew.env          # fill in the database address and token (the file is readable by root only)
   sudo systemctl restart crew
   sudo journalctl -u crew -n 50    # see it tick
   ```
5. `python -m crew forever` also looks at the money summary's version in the database once a minute while it waits (one small
   read). When the tracker or Knowledge saved a new summary, it wakes and runs the money agents (history, watcher, checker,
   habits, runway, conductor, coach) at once, under the same lease as every tick. Nothing to set up: it is on by default, and
   `journalctl -u crew` shows `crew forever money_changed` when it happens (never what changed).
6. Every 10 minutes `crew-update.timer` pulls the newest code from the repository and restarts the crew only when something
   changed. Security updates install themselves (unattended-upgrades).

## If this repository were taken over

Both hosts run whatever code is on `main` with the database token (GitHub on every push and every 15 minutes, the VM within 10
minutes of a push), and that token opens the companion app's whole database. Keep the GitHub account behind two-factor sign-in,
protect `main` (no force-push, pull requests only), add no collaborators, and keep "require approval for outside contributors"
on under Settings, Actions. On the VM you can go further and pull only commits signed with your own key (`git verify-commit`
before the restart in `/usr/local/bin/crew-update`), or a tag you move by hand. If anything looks wrong, rotate the Turso token
and the money token at once and put the new ones in the repository secrets and in `/etc/crew.env`.

## Vercel (optional, a daily nudge)

Not needed. If you want a third host, a daily Vercel cron can run `python -m crew tick --host vercel --budget 250` with the same
two environment variables. The lease keeps it from clashing with the others.

## On your own computer

```
python3 -m crew tick --host local --local ./data      # a folder of JSON files instead of the database
python3 -m crew status --local ./data
```
