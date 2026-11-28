#!/bin/bash
# JOINT10R: STAGE 3, critic_mix (e5 for the user, 2026-11-24 00:58: the PC start tonight on conditions a-g). The policy FROZEN
# at h6c on joint10_s2_avg's clean heads (served exactly as joint10q's start: GATE R against NC0's record; its whole state's
# hash asserted every update); the critic alone trains (cc474091, its own optimizer, stage 1's rate 4e-6), on the NK2
# stream's take as stage 1's (12,000 rows, G games) plus our own games max(1, round(G / 9)), each capped at the take's mean
# rows a game; the own held-out the first 12 games of the served preset; the hold rule on the NK2 held-out (baseline + 0.02
# halves our share, + 0.04 stops the stage). Slots: 15 own, 5 NK2. Evals by the clock as joint10q's. Everything else as
# joint10q's line, which follows.
# JOINT10Q: THE POLICY STAGE FROM THE NEW START POLICY (e5 for the user, 2026-11-23 21:23-21:32): preset h6c on joint10_s2_avg's clean heads
# (v1913, a fresh policy optimizer; joint10p's updates not carried), the hall delay's three zero-start views trained beside
# features.recruit_idle and features.pause_weight; GATE R against arm NC0's record (the same clean base served as this start).
# Everything else as joint10p's line, which follows.
# JOINT10P: THE POLICY ON THE FIXED PRIOR (e5 for the user, 2026-11-23 13:0x; the user: "ok, lets start training the policy").
# Stage 2's line (runtime/joint10b_run.sh, 11-22 05:02) with: the heads-only set (227 policy tensors + features.force_loss,
# features.hall_bonus) at 1e-5, lr_scale_max 1, foresight 0.0004; the start policy's preset h5 in the policy's state (GATE P6
# on H5f's stored decisions); every slot self-play, all seats ours, NO advisor (nk2_advice 0, nk2_inputs false: NK2's view
# inputs 0); Φ's stockpile floor 0.10; evals every 20 updates, rep12 x 3. Start: runtime/saved/joint10_s2_avg.pt (v1913,
# policy_updates 0, md5 50da404d) as the new run's campaign/checkpoint_latest.pt; the critic frozen (cc474091 expected).
# joint10 STAGE 2 (= stage B; e5 for the user, 2026-11-21: "The policy will start exactly using the same poisson and
# parameter as the critic, in phase 2 the critic is frozen and so will the policy parameter be frozen"): the policy alone
# on our own self-play games at 1e-5, the critic frozen (no step: its baselines and the link's targets only), B held at
# the critic's (the rule fed nothing in stage policy). At the stage's start, before its first game, the policy's shared
# layers set to the trained critic's and link_map to the identity (policy_body_from_critic; link_before_again: the link
# reads the state the critic's trunk reads, so it starts at 0); the link at 0.02, fixed, unbalanced. THE CREDIT:
# credit_belly, Poisson day weights at the critic's own B over our rows' daily gains less the critic's daily baselines,
# the end share 0.10 on the week of V_end; the share baseline's trust from the same days (never V7). The gate at the
# policy's first update stops the run if a weighted day's uncalibrated baseline's variance ratio is over 1.2; calibration
# off. The NK2 stream off: every slot plays our own games; the critic's NK2 buffer carry file left as stage A wrote it (a
# return to stage A takes it back). Our own games are never carried over a restart. No CPU pinning (unmeasured for own
# play). The card: the cap 0.7 and the cache kept (critic_keep_cache in stage policy) as in stage A. Evals each 60 min.
# Everything else as stage A's line (the critic's settings unused while it is frozen). Resumes joint10's run dir.
cd "$HOME/projects/alpha_heroes"
export MALLOC_ARENA_MAX=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # (deploy d1: the card's pool flat under the cap)
export ALPHA_EMPIRE_ALPHA=0.5  # (empire.py's u, as joint9: read at import in every process this script starts)
rm -f runtime/train/*-joint10r/drain  # (runtime/drain_restart.sh's: a start always plays)
runtime/memwatch.sh alpha-joint10q > /dev/null 2>&1 &
resume=""
ls -d runtime/train/*-joint10r > /dev/null 2>&1 && resume="--resume"
exec .venv/bin/python -m campaign_model.joint --run joint10r --hours 100000000 $resume --machine configs/machines/rtx5090/joint-gpu-free.toml \
	--battle-from runtime/saved/battle_joint7_frozen.pt \
	--set remote_port=7700 campaign.model_architecture=v2 campaign.model_cell_dim=16 campaign.model_dim=128 \
		campaign.share_target=change campaign.init_from= battle_frozen=true generated_actors=0 \
		campaign.stage=critic_mix campaign.policy_body_from_critic=true campaign.policy_heads_only=false campaign.policy_train_extra=features.force_loss,features.hall_bonus,features.recruit_idle,features.pause_weight,build_loss_view.,recruit_loss_view.,hire_delay_view.,recruit_delay_view.,build_delay_view. campaign.policy_start_record=$PWD/runtime/stage_h6/record campaign.prior_preset=h6c campaign.policy_preset_check=$PWD/runtime/train/20261122-1357-joint10s/campaign/eval_tilt_H5f campaign.link_before_again=true campaign.credit_belly=true campaign.credit_end_share=0.10 campaign.credit_calibrated=false campaign.credit_gate_ratio=1.2 campaign.eval_game_gb=3.0 campaign.critic_days=28 campaign.critic_wire_decode=true campaign.critic_heldout_after=false campaign.critic_heldout_chunk=256 campaign.critic_take_chunk=256 campaign.critic_graphs=true campaign.critic_fused_adam=true campaign.critic_keep_cache=true campaign.nk2_narrow=true campaign.critic_pace=true campaign.belly_hold=true cuda_memory_fraction=0.7 campaign.nk2_teacher_keep=2 campaign.nk2_teacher_light=true campaign.critic_stream_reading_every=1 campaign.critic_heldout_old_every=5 campaign.critic_net=true campaign.critic_body_from_policy=true campaign.critic_lr=4e-6 campaign.critic_head_lr=4e-6 campaign.critic_batch=256 campaign.head_scale=true \
		campaign.nk2_stream=true campaign.nk2_games=8 campaign.nk2_remote=0 campaign.nk2_buffer_carry=true campaign.nk2_days=56 campaign.nk2_rows=12000 campaign.nk2_floor_games=125 campaign.nk2_buffer_cap_games=300 \
		campaign.nk2_heldout_games=150 campaign.nk2_heldout_rows=5000 campaign.nk2_keep_games=300 \
		campaign.learning_rate=1e-5 campaign.link_weight=0.02 campaign.link_balanced=false \
		eval_minutes=100000000 campaign.eval_minutes=60 campaign.eval_own_set=rep12 campaign.eval_own_games=48 campaign.eval_own_every=20 campaign.eval_own_replicates=3 campaign.eval_follow_games=0 eval_every=0 \
		campaign.credit=schedule campaign.share_weight_start=0.1 campaign.share_weight_per_day=0.03 campaign.entropy_floor_weight=0 \
		campaign.nk2_advice=0 campaign.loss_shares=true campaign.teacher_mix=score campaign.teacher_kl=0 campaign.games=12 campaign.critic_own_game_share=0.10 campaign.critic_own_heldout_games=12 remote_slots=15 campaign.inference_device=cpu inference_processes=8 ahead=2 \
		campaign.loss_shares_freeze=0 campaign.target_kl=0.03 campaign.lr_scale_max=1 campaign.memory_steps=2 campaign.privileged_credit=true campaign.exchange_span_advised=true campaign.further_windows=1 campaign.window_budget=6.0 campaign.unseen_exits=true campaign.nk2_inputs=false campaign.nk2_follow=0 campaign.nk2_teacher=false campaign.value_jump_from=0 campaign.value_jump_stop=0 campaign.adv_weight=1 campaign.nk2_choice_games=0 campaign.adv_gain=1 campaign.schedule_action_price=1e-5 campaign.adv_by_kind=true campaign.town_guard=0 campaign.credit_segments=false campaign.value_shared=1.0 campaign.value_shared_from=-100 campaign.end_week_share=1.0 campaign.nk_predict_weight=0 campaign.build_economy=1 campaign.nk_predict_every=8 trunk_beta1=0.9 fixed_mix=true real_share=0.6 league=0.5,0.5,0.0 real_keep=0.12 battle_length_scale=30 campaign.game_seconds=4800 campaign.eval_seconds=1200 campaign.no_town_factor=0.1 campaign.no_town_from=-100 campaign.loop_charge=0 campaign.exchange_close=true campaign.exchange_actions=1 campaign.take_morale=0.5 campaign.take_best_leads=true campaign.value_lr_factor=1 campaign.loop_charge_step=0.03 campaign.loop_charge_from=0 campaign.update_decisions_cap=135000 campaign.update_games_floor=9 campaign.window_balance=true campaign.phi_hero_base=825 campaign.phi_armyless_share=1.0 campaign.phi_lead_weight=0.5 campaign.phi_stock_floor=0.10 campaign.phi_from=0 campaign.phi_ramp=1 campaign.unit_own_form=true campaign.give_all_exact=true campaign.foresight_minibatch_counts=true campaign.foresight_weight=0.0004 campaign.term_grads_every=4 campaign.foresight_outcome_factor=0.526 campaign.foresight_answer_factor=0.735 campaign.foresight_answer_score_factor=0.058 \
	>> runtime/train/joint10r.log 2>&1 < /dev/null
