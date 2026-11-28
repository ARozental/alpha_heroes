#!/bin/bash
# joint10h, THE HEADS-ONLY STEP (the user, 2026-11-22 09:05-09:17 via e5: "one where we only train the heads but fast ...
# while the body is frozen as the same weights as the critic"; "e-4 sounds right"; "ok freeze them too for now"; "not
# exactly a separate run but kinda is, start it now"): the stage-2 line (joint10b_run.sh md5 dde1eb63) with its own run
# (joint10h, log runtime/train/joint10h.log), campaign.learning_rate=1e-4, campaign.lr_scale_max=10 (1e-3 the cap), and
# campaign.policy_heads_only=true (heads_only.py: 366 tensors / 2,601,409 parameters frozen as the critic's, 227 /
# 948,787 trained), from the stage-2 start (runtime/saved/joint10_s2_avg.pt, policy_updates 0).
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
rm -f runtime/train/*-joint10h/drain  # (runtime/drain_restart.sh's: a start always plays)
runtime/memwatch.sh alpha-joint10 > /dev/null 2>&1 &
resume=""
ls -d runtime/train/*-joint10h > /dev/null 2>&1 && resume="--resume"
exec .venv/bin/python -m campaign_model.joint --run joint10h --hours 100000000 $resume --machine configs/machines/rtx5090/joint-gpu-free.toml \
	--battle-from runtime/saved/battle_joint7_frozen.pt \
	--set remote_port=7700 campaign.model_architecture=v2 campaign.model_cell_dim=16 campaign.model_dim=128 \
		campaign.share_target=change campaign.init_from= battle_frozen=true generated_actors=0 \
		campaign.stage=policy campaign.policy_body_from_critic=true campaign.link_before_again=true campaign.credit_belly=true campaign.credit_end_share=0.10 campaign.credit_calibrated=false campaign.credit_gate_ratio=1.2 campaign.eval_game_gb=3.0 campaign.critic_days=28 campaign.critic_wire_decode=true campaign.critic_heldout_after=false campaign.critic_heldout_chunk=256 campaign.critic_take_chunk=256 campaign.critic_graphs=true campaign.critic_fused_adam=true campaign.critic_keep_cache=true campaign.nk2_narrow=true campaign.critic_pace=true campaign.belly_hold=true cuda_memory_fraction=0.7 campaign.nk2_teacher_keep=2 campaign.nk2_teacher_light=true campaign.critic_stream_reading_every=1 campaign.critic_heldout_old_every=5 campaign.critic_net=true campaign.critic_body_from_policy=true campaign.critic_lr=4e-6 campaign.critic_head_lr=4e-6 campaign.critic_batch=256 campaign.head_scale=true \
		campaign.nk2_stream=false campaign.nk2_games=0 campaign.nk2_remote=0 campaign.nk2_buffer_carry=true campaign.nk2_days=56 campaign.nk2_rows=12000 campaign.nk2_floor_games=125 campaign.nk2_buffer_cap_games=300 \
		campaign.nk2_heldout_games=150 campaign.nk2_heldout_rows=5000 campaign.nk2_keep_games=300 \
		campaign.learning_rate=1e-4 campaign.link_weight=0.02 campaign.link_balanced=false \
		eval_minutes=100000000 campaign.eval_minutes=60 campaign.eval_own_set=rep12 campaign.eval_own_games=48 campaign.eval_own_every=4 campaign.eval_follow_games=0 eval_every=0 \
		campaign.credit=schedule campaign.share_weight_start=0.1 campaign.share_weight_per_day=0.03 campaign.entropy_floor_weight=0 \
		campaign.nk2_advice=1.0 campaign.loss_shares=true campaign.teacher_mix=score campaign.teacher_kl=19 campaign.games=20 remote_slots=15 campaign.inference_device=cpu inference_processes=8 ahead=2 \
		campaign.loss_shares_freeze=0 campaign.target_kl=0.03 campaign.lr_scale_max=10 campaign.policy_heads_only=true campaign.memory_steps=2 campaign.privileged_credit=true campaign.exchange_span_advised=true campaign.further_windows=1 campaign.window_budget=6.0 campaign.unseen_exits=true campaign.nk2_inputs=true campaign.nk2_follow=0 campaign.nk2_teacher=false campaign.value_jump_from=0 campaign.value_jump_stop=0 campaign.adv_weight=1 campaign.nk2_choice_games=0 campaign.adv_gain=1 campaign.schedule_action_price=1e-5 campaign.adv_by_kind=true campaign.town_guard=0 campaign.credit_segments=false campaign.value_shared=1.0 campaign.value_shared_from=-100 campaign.end_week_share=1.0 campaign.nk_predict_weight=0 campaign.build_economy=1 campaign.nk_predict_every=8 trunk_beta1=0.9 fixed_mix=true real_share=0.6 league=0.5,0.5,0.0 real_keep=0.12 battle_length_scale=30 campaign.game_seconds=4800 campaign.eval_seconds=1200 campaign.no_town_factor=0.1 campaign.no_town_from=-100 campaign.loop_charge=0 campaign.exchange_close=true campaign.exchange_actions=1 campaign.take_morale=0.5 campaign.take_best_leads=true campaign.value_lr_factor=1 campaign.loop_charge_step=0.03 campaign.loop_charge_from=0 campaign.update_decisions_cap=135000 campaign.update_games_floor=9 campaign.window_balance=true campaign.phi_hero_base=825 campaign.phi_armyless_share=1.0 campaign.phi_lead_weight=0.5 campaign.phi_stock_floor=0.333333 campaign.phi_from=0 campaign.phi_ramp=1 campaign.unit_own_form=true campaign.give_all_exact=true campaign.foresight_minibatch_counts=true campaign.foresight_weight=0.0004 campaign.foresight_outcome_factor=0.526 campaign.foresight_answer_factor=0.735 campaign.foresight_answer_score_factor=0.058 \
	>> runtime/train/joint10h.log 2>&1 < /dev/null
