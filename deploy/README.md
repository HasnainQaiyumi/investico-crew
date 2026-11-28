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
5. Every 10 minutes `crew-update.timer` pulls the newest code from the repository and restarts the crew only when something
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
