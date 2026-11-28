#!/bin/bash
# JOINT10R: STAGE 3, critic_mix (e5 for the user, 2026-11-24 00:58, conditions a-g). On the PC as a unit from runtime/stage_s3
# (files/, old.md5, new.md5, joint10r_run.sh, line.md5). Preconditions: the live code is stage_h6's (old.md5); alpha-joint10q
# running. Steps: joint10q stopped at its next update boundary (its run directory and last checkpoint kept: the fallback);
# the code installed (backup tar); GATE T (tests on the CPU); GATE C (the start's critic hash with the new code); a new run
# directory runtime/train/<stamp>-joint10r with campaign/checkpoint_latest.pt = runtime/saved/joint10_s2_avg.pt (md5 50da404d:
# nothing carried from joint10q); the unit alpha-joint10r under keeper2. GATES: S (the preset's line), R (PASS), the buffers at
# R and the first publish (both models' floors), P6; at the first update: the frozen policy's hash, the own held-out, the
# take, the readings, the buffers after it, the critic's hash moved off cc474091. TB units for joint10r.
# FALLBACK (e5's (f), b1's to pull): a failure, or no first readings in 60 minutes of the unit's start: alpha-joint10r
# stopped (its directory kept), the code back, joint10q started again on its own line (it resumes its run directory).
ulimit -n 65536 2>/dev/null || ulimit -n $(ulimit -Hn)
R=$HOME/projects/alpha_heroes; cd $R; ST=$R/runtime/stage_s3; LOG=$R/runtime/restart_s3_pc.log; RLOG=$R/runtime/train/joint10r.log; QLOG=$R/runtime/train/joint10q.log
PY=$R/.venv/bin/python; FILES="campaign_model/learner.py campaign_model/config.py campaign_model/train.py"
START=runtime/saved/joint10_s2_avg.pt; START_MD5=50da404de4f85732fab1a829e502f0e7
say() { echo "$(date +%T) $*" | tee -a $LOG; }
start_q() {  # (joint10q again on its own line: it resumes its run directory)
	systemctl --user reset-failed alpha-joint10q alpha-joint10q-keeper 2>/dev/null
	systemd-run --user --unit=alpha-joint10q -p KillSignal=SIGINT -p TimeoutStopSec=900 -p KillMode=mixed -p LimitNOFILE=65536 $R/runtime/joint10q_run.sh >> $LOG 2>&1
	systemd-run --user --unit=alpha-joint10q-keeper $R/runtime/keeper2.sh alpha-joint10q runtime/joint10q_run.sh runtime/train/joint10q.log >> $LOG 2>&1
}
back() {
	say "JOINT10R FAILED ($1): alpha-joint10r stopped (its run directory kept); the code back; joint10q started again"
	systemctl --user stop alpha-joint10r-keeper 2>/dev/null; systemctl --user stop alpha-joint10r 2>/dev/null; sleep 3
	tar xf runtime/deploy-backup-s3.tar
	md5sum -c --quiet $ST/old.md5 && say "the code back: old.md5 checks" || say "THE CODE BACK DOES NOT CHECK"
	start_q
	sleep 5; say "alpha-joint10q $(systemctl --user is-active alpha-joint10q)"
	exit 1
}
say "JOINT10R START (preset $(tr ' ' '\n' < $ST/joint10r_run.sh | grep -o 'prior_preset=[a-z0-9]*'), $(tr ' ' '\n' < $ST/joint10r_run.sh | grep -E '^campaign.(stage|games|nk2_games)=' | tr '\n' ' '))"
systemctl --user is-active --quiet alpha-joint10r && { say "alpha-joint10r is running: nothing done"; exit 1; }
systemctl --user is-active --quiet alpha-joint10q || { say "alpha-joint10q is not running: nothing done"; exit 1; }
md5sum -c --quiet $ST/old.md5 || { say "the live code is not stage_h6's: nothing done"; exit 1; }
( cd $ST/files && md5sum -c --quiet ../new.md5 ) || { say "the staged files do not check: nothing done"; exit 1; }
[ "$(md5sum $START | cut -c1-32)" = "$START_MD5" ] || { say "$START is not md5 $START_MD5: nothing done"; exit 1; }
[ "$(md5sum $ST/joint10r_run.sh | cut -c1-32)" = "$(cat $ST/line.md5)" ] || { say "the line's md5 does not check: nothing done"; exit 1; }
n=$(ls runtime/stage_h6/record/records_v*/game_*.pkl 2>/dev/null | wc -l); [ "$n" -ge 6 ] || { say "GATE R's record holds $n games: nothing done"; exit 1; }
ls -d runtime/train/*-joint10r > /dev/null 2>&1 && { say "a joint10r run directory exists already: nothing done"; exit 1; }
# joint10q: stopped at its next update boundary (the line after an update), its run directory and checkpoint kept
mark=$(wc -l < $QLOG); t0=$(date +%s)
until tail -n +$((mark + 1)) $QLOG | grep -qa "^campaign [0-9]*  games"; do [ $(( $(date +%s) - t0 )) -gt 1800 ] && { say "no joint10q update boundary in 30 min: nothing done"; exit 1; }; sleep 5; done
v=$(tail -n +$((mark + 1)) $QLOG | grep -a "^campaign [0-9]*  games" | head -1 | awk '{print $2}')
systemctl --user stop alpha-joint10q-keeper; systemctl --user stop alpha-joint10q; sleep 3
say "joint10q stopped at the boundary after v$v (alpha-joint10q $(systemctl --user is-active alpha-joint10q)); its run directory kept: $(ls -d runtime/train/*-joint10q), checkpoint_latest md5 $(md5sum runtime/train/*-joint10q/campaign/checkpoint_latest.pt | cut -c1-8)"
tar cf runtime/deploy-backup-s3.tar $FILES || back "the backup"
for f in $FILES; do cp $ST/files/$f $f || back "installing $f"; done
( md5sum -c --quiet $ST/new.md5 ) || back "the code not in place"
say "installed: $(for f in $FILES; do echo -n "$(basename $f) $(md5sum $f | cut -c1-8) "; done)"
t=$(CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 nice -n 10 $PY -m pytest -q -p no:cacheprovider campaign_model/tests/test_scorer.py campaign_model/tests/test_hall_save.py campaign_model/tests/test_model_v2.py campaign_model/tests/test_sday.py campaign_model/tests/test_split_eval.py campaign_model/tests/test_heads_only.py battle_model/tests/test_supply_memory.py 2>&1 | tail -1)
say "GATE T (on the PC, CPU): $t"
echo "$t" | grep -qE "^[0-9]+ passed" && ! echo "$t" | grep -q "failed" || back "GATE T: $t"
c=$(CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 nice -n 10 $PY - <<'EOF' 2>/dev/null
import torch
from dataclasses import replace
from campaign_model.config import CampaignConfig
from campaign_model.critic import Critic, load_critic
from campaign_model.learner import mark_resets_done, mirror_empire
from campaign_model.model import build_model
from campaign_model.scorer import critic_hash
ck = torch.load("runtime/saved/joint10_s2_avg.pt", map_location="cpu", weights_only=False)
m = build_model(ck["model_kwargs"]); mark_resets_done(m); m.load_state_dict(ck["model"])
cr = Critic(**ck["critic_kwargs"]).eval(); mark_resets_done(cr.body); mirror_empire(cr.body, m)
cr, _, _ = load_critic(cr, replace(CampaignConfig(), critic_net=True, critic_days=28), ck["critic"], ck["critic_optimizer"])
print(critic_hash(cr), ck.get("version"), ck.get("policy_updates"))
EOF
)
say "GATE C: the start's critic hash, version, policy updates (the new code): $c"
echo "$c" | grep -q "^cc474091e5efb531 1913 0" || back "GATE C: $c"
RUN=runtime/train/$(date +%Y%m%d-%H%M)-joint10r
mkdir -p $RUN/campaign && cp $START $RUN/campaign/checkpoint_latest.pt || back "the run directory"
[ "$(md5sum $RUN/campaign/checkpoint_latest.pt | cut -c1-32)" = "$START_MD5" ] || back "the start checkpoint copy"
cp $ST/joint10r_run.sh runtime/joint10r_run.sh && chmod +x runtime/joint10r_run.sh
say "the run: $RUN (campaign/checkpoint_latest.pt = $START); the line runtime/joint10r_run.sh $(md5sum runtime/joint10r_run.sh | cut -c1-8)"
touch $RLOG; mark=$(wc -l < $RLOG); T0=$(date +%s)
systemctl --user reset-failed alpha-joint10r alpha-joint10r-keeper 2>/dev/null
systemd-run --user --unit=alpha-joint10r -p KillSignal=SIGINT -p TimeoutStopSec=900 -p KillMode=mixed -p LimitNOFILE=65536 $R/runtime/joint10r_run.sh >> $LOG 2>&1
systemd-run --user --unit=alpha-joint10r-keeper $R/runtime/keeper2.sh alpha-joint10r runtime/joint10r_run.sh runtime/train/joint10r.log >> $LOG 2>&1
sleep 5; say "alpha-joint10r $(systemctl --user is-active alpha-joint10r), log mark $mark"
new() { tail -n +$((mark + 1)) $RLOG; }
tb() { new | grep -qa "^Traceback\|^SystemExit\|GATE P6 failed\|GATE R failed\|needs campaign\|frozen policy moved" && back "$1: $(new | grep -a -A8 '^Traceback\|SystemExit\|GATE P6 failed\|GATE R failed\|needs campaign\|frozen policy moved' | tail -4 | tr '\n' ' ' | cut -c1-400)"; }
wait_for() { local pat="$1" t0=$(date +%s); until new | grep -qa "$pat"; do tb "before \"$pat\""; [ $(( $(date +%s) - T0 )) -gt 3600 ] && back "no \"$pat\" within 60 minutes of the start"; systemctl --user is-active --quiet alpha-joint10r || back "the unit not active before \"$pat\""; sleep 5; done; }
wait_for "the start policy's preset"
say "GATE S: $(new | grep -a "the start policy's preset" | tail -1 | cut -c1-200)"
new | grep -a "the start policy's preset" | tail -1 | grep -q "$(tr ' ' '\n' < $ST/joint10r_run.sh | grep -o 'prior_preset=[a-z0-9]*' | cut -d= -f2)" || back "GATE S"
wait_for "^GATE R"
r=$(new | grep -a "^GATE R" | tail -1); say "GATE R: $(echo "$r" | cut -c1-400)"
echo "$r" | grep -q "PASS$" || back "GATE R"
say "the served buffers at GATE R: $(new | grep -a "the served model's buffers at GATE R" | tail -1 | cut -c1-760)"
wait_for "the served model's buffers at the first publish"
say "the served buffers at the first publish: $(new | grep -a "the served model's buffers at the first publish" | tail -1 | cut -c1-760)"
new | grep -a "the served model's buffers at the first publish" | tail -1 | grep -q "phi_stock_floor 0.1,.*the critic's stock floor 0.1;" || back "the floors at the first publish"
wait_for "GATE P6"
p=$(new | grep -a "GATE P6" | tail -1); say "GATE P6: $(echo "$p" | cut -c1-500)"
echo "$p" | grep -q "PASS$" || back "GATE P6"
say "the NK2 stream: $(new | grep -a "the critic's NK2 stream:" | tail -1 | cut -c1-300)"
wait_for "stage critic_mix: the frozen policy's hash"
say "GATE F (the frozen policy): $(new | grep -a "the frozen policy's hash" | tail -1 | cut -c1-200)"
wait_for "stage critic_mix readings"
say "the own held-out: $(new | grep -a "stage critic_mix: the own held-out" | tail -1 | cut -c1-300)"
say "the first take: $(new | grep -a "stage critic_mix take" | head -1 | cut -c1-400)"
rd=$(new | grep -a "stage critic_mix readings" | head -1); say "the first readings: $(echo "$rd" | cut -c1-700)"
hb=$(echo "$rd" | grep -o "hash before the update [0-9a-f]*" | awk '{print $NF}'); ha=$(echo "$rd" | grep -o ", after [0-9a-f]*$" | awk '{print $NF}')
{ [ -n "$hb" ] && [ -n "$ha" ] && [ "$hb" != "$ha" ]; } || back "the critic's hash did not move in the first update (before $hb, after $ha)"
echo "$rd" | grep -q "NK2 held-out [0-9]" || back "the NK2 held-out not read at the first update (no baseline)"
say "the buffers after the first update: $(new | grep -a "after stage critic_mix's first update" | tail -1 | cut -c1-760)"
say "the critic's update line: $(new | grep -a "^campaign critic update" | head -1 | cut -c1-200); the first update $(( ($(date +%s) - T0) / 60 )) min after the start"
tb "at the first update"
# The TB: the relay (the run's tensorboard -> tb_clean/joint10r), the progress and games units, alpha-tb with joint10r in its spec
systemctl --user reset-failed alpha-tbrelay-r alpha-tbprog-r alpha-tbgames-r 2>/dev/null
systemd-run --user --unit=alpha-tbrelay-r /usr/bin/nice -n 15 $PY $R/runtime/tb_relay_j10.py $R/$RUN/tensorboard/main $R/runtime/tb_clean/joint10r 60 $R/runtime/tb_clean/joint9_overrides_none.json eval_rep12 plain >> $LOG 2>&1
systemd-run --user --unit=alpha-tbprog-r /usr/bin/nice -n 15 $PY $R/runtime/stage_gap/tb_progress_j10b.py $R/$RUN/campaign/progress.csv /dev/null $R/runtime/tb_clean/joint10r 60 >> $LOG 2>&1
systemd-run --user --unit=alpha-tbgames-r /usr/bin/nice -n 15 $PY $R/runtime/tb_games_j10p.py $R/$RUN/campaign/games.jsonl $R/runtime/tb_clean/joint10r 120 >> $LOG 2>&1
spec=$(systemctl --user show -p ExecStart alpha-tb | grep -o "logdir_spec [^ ]*" | cut -d' ' -f2)
echo "$spec" | grep -q "joint10r:" || spec="joint10r:$R/runtime/tb_clean/joint10r,$spec"
systemctl --user stop alpha-tb; systemctl --user reset-failed alpha-tb 2>/dev/null
systemd-run --user --unit=alpha-tb /usr/bin/nice -n 10 $R/.venv/bin/tensorboard --logdir_spec $spec --port 6008 --bind_all --reload_multifile=true --samples_per_plugin scalars=5000 >> $LOG 2>&1
sleep 20
say "TB: alpha-tbrelay-r $(systemctl --user is-active alpha-tbrelay-r), alpha-tbprog-r $(systemctl --user is-active alpha-tbprog-r), alpha-tbgames-r $(systemctl --user is-active alpha-tbgames-r), alpha-tb $(systemctl --user is-active alpha-tb)"
systemctl --user stop alpha-tbrelay-q alpha-tbprog-q alpha-tbgames-q 2>/dev/null  # (joint10q's own TB units: its run stopped; its charts stay in tb_clean/joint10q)
say "JOINT10R IN (gates T C S R P6 F, the floors, the first take and readings, the critic's hash moved): $RUN"
