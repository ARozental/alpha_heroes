"""The campaign side of a joint run (learner.py; battle_model/train.py runs it when campaign.games > 0): its games, its
updates, its evaluation. Set from the command line as campaign.<name>=<value>, as ppo.<name> is."""
from dataclasses import dataclass


@dataclass(frozen=True)
class CampaignConfig:
	# Self-play games: a new random map each (play.make_map), every player our campaign model, every player's battle
	# our battle model (the wandering monsters are BattleAI, as in a real game: play.play's neutral_ai), whose records go
	# to the battle learner as real games' do
	games: int = 0  # played at once; 0: no campaign training (a battle-only run)
	# Each game's last day, drawn per game (learner.draw_days): days_min plus a geometric number of days with mean
	# days_tail, at most days_max. Past days_min every day is as likely to be the last as the one before (the user,
	# 2026-10-28: the 7-day horizon can't see what pays later, so the end head V_end learns the share at the game's
	# end): the model can't see the end coming, so nothing is worth grabbing just before it, and V_end, from any day,
	# looks ~days_tail days past days_min. The AI never sees the cap (it only stops there); evaluations stay at eval_days
	days_min: int = 28
	days_tail: float = 28.0
	days_max: int = 112
	players: tuple = (2, 3, 4)  # drawn uniformly (the user: more than 2 players)
	sizes: tuple = (36,)  # map width and height, drawn uniformly (the user: small maps only, for now)
	# Bigger maps (docs/map_size_plan.md: the model reads one a block of tiles a cell): every big_game_every-th game a
	# supply draws on a generated map big_game_size a side (0: never; "give it one large map to see what happens"). A
	# game's time limit (game_seconds, eval_seconds, a teacher's) grows with its map's area (play.time_scale); the day
	# caps stay as they are
	big_game_every: int = 0
	big_game_size: int = 144
	game_map_share: float = 1 / 3  # games on one of the game's own maps (maps.GAME_MAPS), the rest on generated ones
	levels: int = 2  # with the underground (the user: water and underground stay on)
	water: str = "random"
	game_seconds: int = 2400  # headless.sh's limit for one game; 2400, not 1200, since 2026-11-01: joint7's games of long day caps reached days 64-105 of ~112 by 1200 s and were killed, 74 of ~1,170 (their records not trained on). Since the games have taverns and dwellings (2026-10-29) a 56-day game takes ~200 s (~2,200 decisions) and a 113-day one ~560 s
	niceness: int = 10  # as the generated battles'
	temperature: float = 1.0
	# The campaign family's inference server
	inference_processes: int = 1
	inference_threads: int = 2
	# The campaign server's device: "auto" = CUDA when there is one (one process batches every game; on the CPU a decision
	# costs 5-10 ms of a core, the machine's games' biggest share), else the CPU (Apple's GPU is slower for these small
	# batches and cannot be shared between threads); or e.g. "cpu", "cuda"
	inference_device: str = "auto"
	# Updates (train.ppo_update), with their own optimizer
	decisions_per_update: int = 8192
	min_games_per_update: int = 4  # one game's decisions are alike: an update takes several games
	max_record_age: int = 4  # model versions: older decisions are dropped
	learning_rate: float = 1e-5  # at most 3e-5, 1e-5 recommended (the user's rule, 2026-10-31; was 1e-4)
	# The critic on its own timescale (docs/optimizer_plan.md step 1, 2026-11-06; the user's OK for the value group above
	# the 3e-5 cap, which was the policy's): the value heads' parameters (train.VALUE_MODULES) at learning_rate x this.
	# Two-timescale actor-critic wants the critic the faster: at the policy's rate a label change took ~200 updates to
	# re-fit and the readouts' rms was 0.006-0.012 after 1,300 updates
	value_lr_factor: float = 10.0
	# The KL control's lr_scale scales the value group too (the plan's wording). False: the critic's rate is its own. Its
	# parameters never move the policy, so the policy's KL is no reason to slow them, and a KL target cut 4x (step 2)
	# would have cut the critic's rate with the policy's
	value_lr_kl: bool = False
	# The trunk's momentum (step 5): Adam's beta1 for the groups that are not the value heads' or the corrections'
	# (trunk, embeddings, type). For pure noise Adam steps |m| / sqrt(v) ~ sqrt((1 - beta1) / (1 + beta1)): 0.23 at 0.9,
	# 0.16 at 0.95, at full size whatever the signal; the campaign's median ratio was 0.17-0.26
	trunk_beta1: float = 0.95
	target_kl: float = 0.015
	# The KL target inflated by the teacher's share against the policy's (1 + kl_teacher: 0.015 x 4 = 0.06 at the 60%
	# teacher share). False since 2026-11-06 (step 2): the target is target_kl, the actor on the slow timescale
	kl_teacher_inflation: bool = False
	lr_scale_max: float = 1.0
	passes: int = 2
	batch_size: int = 256
	micro_batches: int = 4  # each minibatch's forward and backward in this many parts, their gradients summed: the same step at a fraction of the peak memory
	# The memory's training (train.sequence_order, model_v2.forward_steps): each pass's rows as sequences of this many of
	# a player's consecutive decisions, each after the first reading the memory the one before left, so the losses'
	# gradient reaches the writer. 1: every decision alone on its recorded memory, which no loss ever reached (the writer
	# frozen as the imitation left it, 2026-11-04). A micro-batch's rows must be a multiple (batch_size / micro_batches)
	memory_steps: int = 1
	prepass_batch: int = 0  # the update's first pass (no gradients: the KL anchor, the old values) in batches of this many; 0: a micro-batch's
	cuda_graphs: bool = True  # on CUDA: the update's forward and backward replayed from recorded graphs (graphs.py: launches cost under WSL)
	step_graphs: bool = True  # with cuda_graphs: a micro-batch's forward, loss and backward as one recorded graph (graphs.StepGraph)
	convert_in_graphs: bool = True  # with cuda_graphs, on CUDA: the wire's conversion (records.inputs_on_device, ~250 small kernels a micro-batch, ~20 ms of the main thread's ~58 under WSL, 2026-11-03) recorded in the update's graphs, which take the bytes as sent; each such graph checked at its first replay, the conversion done outside again if one fails
	# The window balance (b1 for e5, 2026-11-16): each minibatch's sequences re-dealt among its micro-batches by their
	# windows (train.balance_order), so that no micro-batch holds more than window_budget a decision while the minibatch
	# itself does not; such a micro-batch was stepped eagerly over every hero slot, never graphed (35% of v3509's steps,
	# 54.8 s a step against 18.6). The minibatch's rows and its counts unchanged: its gradient the same up to the order of
	# summation, given foresight_minibatch_counts (without it the foresight's per-micro-batch means move: refused). False:
	# the order as dealt, bit for bit
	window_balance: bool = False
	window_budget: float = 4.0  # with cuda_graphs: hero windows computed a decision (model_v2.windows_of), of OWN_HEROES slots: the same outputs for a batch with no more windows (it computes every slot otherwise); the PC's games, 2026-11-03: 2.8 heroes a decision, never more than 4; further windows (below) add theirs, ~0.4 a hero in the games looked at: 5.0 with them. 0: every slot
	# Schema 17 (2026-11-10), the games' side of it (play.window_settings: AlphaMapAI's environment, every game's alike).
	# further_windows: the windows a hero may have beside its own (ALPHA_MAP_FURTHER_WINDOWS; 0: none, the windows as
	# before): a square of one level around tiles it reaches today that its own window does not show, in a window slot
	# no hero holds, its tiles MOVE targets. Before it nothing past a gate or a monolith was a MOVE's target (the window
	# is the hero's own level's) nor a TRAVEL's (its areas are a day or more away): the way through was a MOVE onto the
	# gate, a tile worth nothing. One, not more: in a Nullkiller2 game of 40 days (36 x 36, two levels) 43% of the
	# hero-turns had such tiles, a median of 31 against 77 inside the hero's window; a second window held a median of 8
	# more, a third 3, each as much work as a hero's own (the forward on the Mac's CPU: 27.2 ms a decision at 3 windows,
	# +1.6 a window; a game client's CPU the same with them and without, 4.4-4.7 against 4.5-4.6 ms a decision).
	# A label change too: Nullkiller2's advised tiles past a gate become MOVE labels (18 of 865 MOVE labels, 32 of 1,192
	# accepted entries in one game of ours with its advice): measure the type drift after the first update
	further_windows: int = 1
	# unseen_exits: TILE_UNSEEN_EXIT and OBJECT_UNSEEN_EXIT set (ALPHA_MAP_UNSEEN_EXITS; False: never, the prior as
	# before): a gate's or monolith's entrance no exit of which we have seen. VCMI's pathfinder goes through one only to
	# an exit the player sees, so nothing past it is a target and the entrance itself, with nothing on it and the land
	# around it long revealed, was worth nothing; it is priced as a whole sight of new land (model.tile_features'
	# explore; its TRAVEL area as unrevealed, features.unseen_exits), as Nullkiller2's ExplorationBehavior sends a hero
	# into each. A prior change of its own: turn it on apart from further_windows
	unseen_exits: bool = True
	# Schema 19 (2026-11-11, the user's go-ahead: Nullkiller2's insight as inputs, its labels no longer a loss), the games'
	# side (play.nk2_settings): nk2_inputs, AlphaMapAI's advisor plans before every turn decision and its candidates,
	# tier and threats are the model's inputs (ALPHA_MAP_NK2_INPUTS), in training games, evaluations and paired evaluations
	# alike; nk2_input_dropout, the share of training games played without them (g_nk_present 0 throughout, as where it
	# would be too slow or in play without Nullkiller2), drawn from the game's seed: the policy learns to play from the
	# plan head's prediction as well. Both off by default (main's games as before): the deploy turns them on
	nk2_inputs: bool = False
	nk2_input_dropout: float = 0.0
	# The share of training games that show Nullkiller2's OWN CHOICE among the inputs (the user, 2026-11-11: "this can
	# work, but it is also super risky in the sense that we will only learn to fix NK2 and not really learn good moves in
	# general"). In the rest (ALPHA_MAP_NK2_CHOICE=0: g_nk_action, g_nk_index, g_nk_cell left 0) the follow mixture and
	# the advantage head's named term are off and our own policy plays the whole game, at full gradient on its own
	# states, its candidates, scores, plan and threats still among the inputs. One setting a game, every player in it
	# alike (never a hidden-choice player against a follower: that would be training against Nullkiller2), drawn from
	# the game's seed apart from nk2_input_dropout's draw (play.nk2_settings); evaluations and paired tests show it.
	# 1.0: every game shows it, as before
	nk2_choice_games: float = 1.0
	# The update's inputs decoded ahead in this many threads (train._prefetched: zlib, ~430 decisions/s a thread on the PC). With
	# the step recorded whole the PC's update waited ~15 s for 3 of them, the CPU half idle (2026-10-31): each decision is
	# decoded three times an update (the first pass, two passes)
	decode_threads: int = 3
	# Every this many updates, each loss term's gradient noise scale by game phase (train.loss_noise; ~40 s on the PC); 0: never
	noise_every: int = 10
	clip: float = 0.2
	value_weight: float = 0.5
	growth_weight: float = 0.5  # each growth head's weight in the value loss, a share head's 1 (labels.py: helpers)
	# Entropy: a floor, not a bonus (battle_model/losses.py, 2026-10-28): decisions whose entropy is under entropy_floor
	# are pushed back up; the bonus (0.01 until then) is off
	entropy_weight: float = 0.0
	entropy_floor: float = 0.3
	entropy_floor_weight: float = 0.1
	grad_clip: float = 0.5
	# Clipping by parameter group (step 6; train.GRAD_GROUPS, train.clip_gradients): each group's gradient clipped at its own
	# median norm, so a spike in one (the corrections' x10 step, the value heads' ~350 weight) no longer shrinks the
	# others' on that step, then every group times grad_clip / the median total norm: the scale Adam's moments were
	# built at (the one clip at grad_clip always bound, the norm ~10; clipped at their own medians the trunk's gradients
	# would be ~25x larger at once, and with a second moment ~1,000 steps slow its steps up to ~6x their size for hours).
	# The medians are the first grad_clip_calibration optimizer steps' (the one clip meanwhile), kept in the checkpoint;
	# grad_clip_groups ("trunk:0.4,value:9,...") sets them by hand instead. False: the one clip at grad_clip
	grad_clip_by_group: bool = True
	grad_clip_calibration: int = 200
	grad_clip_groups: tuple = ()
	grad_clip_since: int = 0  # clips calibrated before this version are measured again (a deploy's recalibration; 0: kept)
	# AdamW weight decay of the prior corrections (train.make_optimizer; model.CORRECTION_STEP 10): under a steady push a
	# correction settles at ~CORRECTION_STEP / prior_decay = 2 (a log-gain of 2 is the x5 bound; +2 logits), under noise
	# near 0; left alone it halves in ~1,400 steps (lr 1e-4: 5e-4 a step), ~45 minutes of joint1's updates
	prior_decay: float = 5.0
	# The policy's advantage (labels.horizon_advantages): aimed at the share 7 days on, the longest horizon; the step's
	# estimate (V7 at the next turn decision that day, or V5 two days on) mixed with the real outcome by how much the
	# value heads are trusted (their explained variance over the share prior's, 1 / players, smoothed: 0 at EV <= 0, 1 at
	# EV >= trust_full_ev; plain EV credited the player count, which the heads start from): the
	# outcome's share falls from all of it to outcome_share_min, and the 2-day shortcut (myopic_weight) fades to 0.
	# outcome_share_min and trust_full_ev set the value heads' grades too (labels.ladder_targets, learner.grade_trust).
	# "mix": the old advantage, the flat mix of the shares 2, 5 and 7 days on minus the mix of the heads
	# "attributed" (2026-10-31, the user and e5's idea; train.ppo_update): the parts of our log share's change over 7 days
	# that our decisions make, d log share = (1 - share) d log V_ours + taken / V_all - the others' own growth: our value's
	# log growth less the growth head G7's forecast, times (1 - our share), plus what we took from the other players
	# (labels.attributed_labels: battles against their heroes, their towns and income that became ours); the others' own
	# growth, and the luck we cannot see in it, left out. Measured first (train.loss_noise, v331): the gradient noise scale
	# of our growth's credit 1,310 decisions early against the share's 2,979 and the horizon credit's 5,312; mid and late
	# games no signal at all for the horizon credit. The end credit stays in at attributed_end_weight (denial, which no
	# event records: racing them to a mine), both standardized first
	# "schedule" (the user, 2026-10-31; needs share_target "change"): w x the share's surprise (its logit's real change
	# over 7 days less V7's forecast) + (1 - w) x the growth's (our value's real log growth less G7's), w = min(1,
	# share_weight_start + share_weight_per_day x day): early on growth counts most (the share moves with rivals we cannot
	# see yet), late the share (destroying them); the end credit stays in at attributed_end_weight
	credit: str = "schedule"  # (the default since 2026-11-01: what runs; it needs share_target "change")
	share_weight_start: float = 0.1
	share_weight_per_day: float = 0.02
	share_weight_side: float = 36.0  # the map side share_weight_per_day is for: a map of side S ramps at that x share_weight_side / S (the user, 2026-11-03: faster, and slower on bigger maps, where rivals are met later); 0: the same on every map
	attributed_end_weight: float = 0.2
	# The schedule credit's price of an action (the user, 2026-11-09: "reduce num_actions x tiny_const from the day+N
	# rewards"; 0: none, as it runs): taken from a decision's 7-day credit for each action the player makes from that
	# decision on through the week (labels.actions_ahead: turn and exchange decisions other than END; the policy's
	# credit only, the heads' labels stay the real outcomes). The user's size: 2e-6, at most 2e-5 ("as high as /10
	# instead of /100 but no higher" of the step credit's 2e-4). On 8 joint7 games a decision has 107 actions ahead in
	# its week (std 38; 8.7 of them that day): at 2e-6 the charge is 0.0002, 0.30% of the 7-day outcome's spread
	# (0.0725); at 2e-5 3.0%. What one decision moves of it is its own action (0.003% of the spread at 2e-6) or, ending
	# the day, the day's rest (0.024%; ten times those at 2e-5). A nudge by design: nothing to see within a night
	schedule_action_price: float = 0.0
	# The loop charge (the user, 2026-11-14: penalties on exchanges that are strictly useless, "exchanging nothing,
	# exchanging back"; e5's design): a constant in the advantage's own standardized units, taken from the decisions inside
	# a loop (labels.loop_rows: a pair of our heroes back, the same day, in a state it was already in, both holdings exactly,
	# with no battle or question of the player between; every exchange decision but END inside it, and the turn MOVE that
	# opened a dialog wholly inside it), after the blend, the standardization and adv_by_kind, on those rows alone; never
	# in a value target, nor in the advantage head's (the policy reads the head: it would count twice). Ramped by version
	# alone from loop_charge_from: min(loop_charge, loop_charge_step x (version - loop_charge_from + 1)), 0 before. On line
	# 76's games 22% of our decisions lie inside such loops (16% exchange decisions, 6% meeting MOVEs). 0: none, bit for bit
	loop_charge: float = 0.0
	loop_charge_from: int = 0
	loop_charge_step: float = 0.01
	# The update's size cap (e5, 2026-11-14: deploy 77/78's longer games made 20 games 105k-185k decisions, their restored
	# inputs 2.2-3.9 GB at the update's peak against line 76's ~1.8 GB, and that peak is what the supply's memory gate keeps
	# free): an update takes its waiting games oldest first as before, and stops once it holds update_games_floor games and
	# the next one would take it past update_decisions_cap decisions; the games left wait for the next update (learner._take,
	# take_count). 0: off, the update as before bit for bit
	update_decisions_cap: int = 0
	update_games_floor: int = 12
	outcome_share_min: float = 0.25
	myopic_weight: float = 0.5
	trust_full_ev: float = 0.4
	# Trust as a floored slow average (step 4; learner.trust): max(trust_floor, its exponential average at trust_memory a
	# update, ~50 updates), not today's value: a re-fit (a label or a Φ change) cut it 0.40 -> 0.25 and the credit went
	# three quarters Monte Carlo, slowing the re-fit's own signal. 0 and 0: today's value, as before
	trust_floor: float = 0.4
	trust_memory: float = 0.98
	# The end head's credit (labels.end_advantages): the policy's advantage is (1 - b) x the 7-day one + b x the end
	# one, b = end_credit_max x the trust in V_end (its explained variance at the day starts over the share prior's,
	# 1 / players, smoothed, over trust_full_ev): while V_end predicts the end no better than the player count does,
	# the 7-day credit alone; as it learns, the credit moves to the end (the user: "maybe moving to use it late during
	# training"). 0: V_end is trained and logged only
	end_credit_max: float = 1.0
	# The end credit's week share fixed (e5 for the user, 2026-11-13, deploy 75): below 0 (-1) as before, end_credit's
	# 1 - (1 - outcome_share_min) x the trust in V_end; 0..1 that share at every update. Only the credit's mix: the value
	# heads' and V_end's grades stay outcome_share_min's (ladder_targets, end_targets). At 1, the week alone: a row whose
	# week is unknown (the last week of a game stopped by the time limit: no real end) gets no end credit, not the one-step
	# part (its 7-day credit stands; with neither it is not credited); learner columns end_week_share, end_credit_none
	end_week_share: float = -1.0  # (above 1 reads as 1)
	# The policy's credit by action type, a reading (e5, 2026-11-13: the live line collected no per-type evidence under the
	# schedule credit, which is how the end credit's pay to ARMY went unseen): each update adds the blended advantage's,
	# the 7-day part's and the end part's gap by action type against the same game-player's other turn decisions (the
	# games that hid Nullkiller2's own choice, as credit_evidence) to an evidence table kept in the checkpoint (learner
	# type_evidence, faded as credit_evidence); logged, never read by training; an error in it is a FAILURE line and the
	# update goes on. False: none of it computed
	type_evidence: bool = True
	# B1b's bit read as "visited" (e5, 2026-11-13: the pull to an object that gives this hero nothing is in the learned
	# side, which reads "not visited by this hero"; B1, which set VCMI's bits, cut such arrivals 442 -> 24 in 96 games,
	# B1b's own bit alone 442 -> 380): at the model's input, in the graph, once before any reader (model_v2's
	# read_inputs, features.empty_as_visited), w_flags gains TILE_VISITED_BY_HERO where TILE_EMPTY_FOR_HERO is set and
	# m_visitors gains m_empty; the raw bits stay. Carried in the weights (features.empty_as_visited, the learner's
	# fill), as ALPHA. False: B1b's inputs as they are, bit for bit
	empty_as_visited: bool = True
	# GIVE_ALL's shown gain (model.multi_gain) with the creature VCMI's bulk move leaves the giver when every stack would go
	# (features.bulk_kept; e5 for the user, 2026-11-15: the give's gain = the true change of Φ). Carried in the weights
	# (features.give_all_exact, the learner's fill). False: multi_gain as before, bit for bit
	give_all_exact: bool = False
	# The user's upgrade rule (2026-11-15): u at a creature's own form, not its unupgraded one (empire.py unit_own_form), for
	# the labels (the learner's EmpireConfig, the labeler's) and the model's Φ (features.empire_unit_own). False: as before
	unit_own_form: bool = False
	# B2's no-town factor for the run (e5 for the user, 2026-11-13): a player's Φ x f while it owns no town, ramped by the
	# version alone, stateless as value_shared: f = max(no_town_factor, 0.9 ** (version - no_town_from + 1)) from
	# no_town_from, 1 before (about 22 updates to 0.1), so the value targets take no step; the learner's EmpireConfig for
	# the labels (its own and the labeler's, a game's from its arrival: at most MAX_LABEL_STALENESS updates old) and the
	# model's buffer (features.empire_no_town) take the same f each update. 1 (the default): none of it
	no_town_factor: float = 1.0
	no_town_from: int = 0
	# Φ's heroes and the armies they lead (e5 for the user, 2026-11-15): a hero's own base (empire.py hero_base: 1500, the
	# target 825), its share of it with no army (armyless_share: 0.55, the target 1.0: the base whatever its army) and the
	# lead weight h (lead_weight: 1, the target 0.5: an army at its worth x (1 + h x (its multiplier - 1)), a hero's and
	# one no hero leads alike, a starting hero's purchase still neutral). Each moves from today's value (empire.HERO_BASE,
	# ARMYLESS_SHARE, LEAD_WEIGHT) to its target in phi_ramp equal steps from phi_from, stateless as no_town_factor's
	# (learner.phi_now): the learner's EmpireConfig for the labels (its own and the labeler's) and the model's buffers
	# (features.phi_*) take each update's. The model's stakes keep today's constants. At today's values (the defaults)
	# nothing changes, bit for bit
	phi_hero_base: float = 1500.0
	phi_armyless_share: float = 0.55
	phi_lead_weight: float = 1.0
	phi_from: int = 0
	phi_ramp: int = 20
	# The stockpile discount (the user, 2026-11-15; empire.py stock_floor f): each resource above its threshold counts at a
	# marginal value falling toward f; the income counts at its flat price (not discounted); ramped with the phi_ values
	# from phi_from (1 today, 1/3 the target), into the labels and the model's buffer; 1: as before, bit for bit
	phi_stock_floor: float = 1.0
	# The last town's stake term of B2's prior ((1 - f) x phi more at stake when we own exactly one town; e5: most of every
	# game, a read input's size on common states): off (the default), the stake as before; its own decision later
	no_town_last_town: bool = False
	# The end credit's own check (b1, 2026-10-31): V_end's step estimate of the end is checked by action type as the 7-day
	# one is (labels.credit_trust over learner.end_evidence); as it fails, the end credit's step part gives way to its week
	# part, as the 7-day credit's step gives way to the week's outcome. Its steps were off by type as the 7-day ones (travel
	# t +8, hire -7, end -5, move -5, build +3..8; ~0.003 of a share), and nothing held them back
	# Off by default: on since 10:29 together with an info-spell mask (10:05-10:44), and the eval against Nullkiller2 fell from
	# 0.22 to 0.07, then 0.12 with the mask undone; to be tried alone against the 48-game eval (2026-10-31)
	end_credit_check: bool = False
	# "turns" (the default since 2026-10-30): the campaign updates run between battle updates, on the battle learner's
	# device and thread, whichever has its data first (battle_model/train.py: one GPU process for both models; on a
	# Windows GPU every process is a time slice taken from the trainer). "process": in a process of their own
	# (learner.UpdateProcess) on `device`; "thread": in a thread of the battle trainer's process, on `device` ("cpu":
	# Apple's GPU fails when two threads use it)
	learner: str = "turns"
	device: str = "auto"  # "auto": CUDA or Apple's GPU when there is one (process), the battle learner's (turns)
	torch_threads: int = 8  # the campaign learner's CPU threads (torch's pool is shared by the process: 0 leaves it)
	# "v1": model.CampaignModel; "v2": model_v2.CampaignModelV2 (docs/campaign_model_v2_draft.md: typed encoders, owners,
	# the whole map's tiles, foresight heads, every logit a match; cell_dim 16 for it). v2 the default since 2026-11-01,
	# at its sizes (dim 128, cell_dim 16): what runs
	model_architecture: str = "v2"
	foresight_weight: float = 0.2  # v2: each foresight head's loss weight (foresight.py; its gradient share is logged)
	# The foresight's means over the whole minibatch (foresight.foresight_loss's counts; 2026-11-15, e5, the micro-batch
	# equivalence test and army/fsweight.py): False, each part is a micro-batch's own mean at its share of the rows, so a
	# label's weight depends on how many labels share its 64 rows (2.6-4.8x inside a minibatch, up to 28x) and a
	# micro-batch with none drops the part. True: each mask counted over the minibatch (row_counts), the micro-batches
	# adding up to the minibatch's mean whatever micro_batches is; the sparse parts then at their factors, set to the
	# share of micro-batches that held one of their labels to keep the weight they trained at (the battle outcome 0.526,
	# the answers 0.735, the answer's score 0.058; their designed weight, 1, is the user's call)
	foresight_minibatch_counts: bool = False
	term_grads_every: int = 0  # (heads-only: each loss term's gradient on the trained set on a step's first micro-batch every this many steps, summed over the update, saved to run/campaign/term_grads/v<version>.pt; 0 off)
	foresight_outcome_factor: float = 1.0
	foresight_answer_factor: float = 1.0
	foresight_answer_score_factor: float = 1.0
	model_dim: int = 128
	model_cell_dim: int = 16
	model_heads: int = 4
	model_layers: int = 2
	seed: int = 0
	init_from: str = ""  # a campaign checkpoint a new run starts from (its weights; a new optimizer)
	# A new run's training controls taken from this campaign checkpoint, none of its weights or its optimizer (the user,
	# 2026-11-18: a fresh run under today's settings from its first update): the loss shares' weights (loss_scale's, the
	# balancer's memory of norms left fresh) and the value heads' held weights (head_weights_frozen). A resume ignores it
	controls_from: str = ""
	# END's trainable starting preference in an EXCHANGE decision (the user, 2026-11-18, for the fresh run: "let's give that
	# option a plus to its logit as is"): model.CustomFeatures.exchange_close_start onto END's type score at exchange rows
	# alone. False: the model as before, bit for bit
	exchange_close: bool = False
	# The model's decisions in one exchange dialog at most (the game's ALPHA_MAP_EXCHANGE_ACTIONS; play.window_settings: every
	# game of a run alike, training and evaluation): 8 as before; 1 (the user, 2026-11-18, the fresh run): one action a
	# meeting, then the dialog closes, END its "leave as is"
	exchange_actions: int = 8
	# Morale at this weight in our best army (the game's ALPHA_MAP_TAKE_MORALE; AlphaMapAI's MoraleWeight.h: TAKE_BEST,
	# TAKE_BEST_FAST and their x_take_* inputs): each stack x (1 + weight x its morale's battle chance). 1.0: Nullkiller2's
	# getBestArmy weighting, as before; 0.5 the fresh run's (the user, 2026-11-18: "make that half this effect")
	take_morale: float = 1.0
	# TAKE_BEST leads GIVE_ALL (the user, 2026-11-18: the default hand-over morale-aware): wherever TAKE_BEST is legal for
	# the same receiver, GIVE_ALL's starting preference at most TAKE_BEST's - 1 (model.CustomFeatures.multi_prior;
	# take_leads_on in the weights); GIVE_ALL stays legal. False: as before, bit for bit
	take_best_leads: bool = False
	# The separate critic network (the user, 2026-11-18; campaign_model/critic.py): the policy loses the value heads'
	# gradient; the credit's per-row baselines (V7, G7, V_end) are the critic's; it trains on one decision drawn per
	# player-day (and critic_pool's rows, up to critic_pool_share of its positions); the link loss (link_weight) on those
	# rows pulls the policy's state toward the critic's. False: as before, bit for bit
	critic_net: bool = False
	critic_dim: int = 0  # (0: the policy's model_dim)
	critic_cell_dim: int = 0  # (0: the policy's model_cell_dim)
	critic_layers: int = 0  # (0: the policy's model_layers)
	critic_lr: float = 1e-4  # the critic's body; its head at learning_rate x value_lr_factor (the value group's)
	# The critic's heads' rate (the privileged head and the free head; e5 for the user, 2026-11-21: stage A at 4e-6,
	# "divide it by 5"), apart from the policy's learning_rate. 0: learning_rate x value_lr_factor (as before). Both
	# rates are the line's at every start: a resumed optimizer's saved rates are replaced (critic.rates_as_configured)
	critic_head_lr: float = 0.0
	critic_batch: int = 64  # the critic's rows a step (its gradient over them)
	link_weight: float = 1.0  # the link loss's weight in the policy's loss (sized on a smoke: its gradient on the body ~ the policy loss's)
	# The link on the loss shares (config.loss_shares: its weight x the balancer's, steered to its share). False (the
	# user via e5, 2026-11-18: "is it possible that the link_loss is too strong? ... it is a moving target after all"; a
	# share kept constant pulls at full strength when the states already match): the balancer's link weight held at 1,
	# link_weight alone sets it, the link's share a reading only; policy and foresight balanced between themselves
	link_balanced: bool = True
	critic_pool_share: float = 0.5  # the NK2 stream's share of the critic's rows an update (nk2_rows 0: by this share of our own rows)
	# The critic's Nullkiller2 games, made on the fly and each used once (the user, 2026-11-19: "there shouldn't be a pool at
	# all! the IterableDataset should hold code to make them on the fly"; campaign_model/nk2_stream.py, supply.Games' kind
	# "nk2"): nk2_games of them at once on this machine, nk2_remote loader workers for remote slots; each an all-Nullkiller2
	# game of nk2_days, slimmed, its history checked, labelled at the learner's empire; an update takes nk2_rows trained rows
	# (0: critic_pool_share of the update's rows, as the store's take was) of the buffer, leaving nk2_floor_games games' groups
	# in it for mixing; the first nk2_heldout_games games are the fixed held-out (nk2_heldout_rows trained rows, saved);
	# no game starts while the buffer holds nk2_buffer_cap_games games
	nk2_stream: bool = False
	nk2_games: int = 0
	nk2_remote: int = 0
	nk2_days: int = 56
	nk2_rows: int = 0
	nk2_floor_games: int = 125
	# (e5 for the user, 2026-11-20: "we should carry it for NK2 games only, not for self play ever") the NK2 stream's
	# buffer written at a PLANNED stop (SIGINT / SIGTERM, never a crash) and taken back once at the next start
	# (NK2Stream.save_buffer / load_buffer: the file claimed before it is read, so a game is used at most once). Our own
	# games never: this touches the NK2 stream alone
	nk2_buffer_carry: bool = False
	nk2_heldout_games: int = 150
	nk2_heldout_rows: int = 5000
	# (e5 2026-11-22: stage scorer) the held-out from this start's own new games only (their seeds a nonce of the start's: never
	# drawn before), never from the carried buffer's
	nk2_heldout_fresh: bool = False
	nk2_buffer_cap_games: int = 300
	campaign_game_gb: float = 3.0  # our own games' cap, the same (joint9's clients: 0.23 GB on average, the highest sample's mean 0.83 GB)
	eval_game_gb: float = 3.0  # an eval game's process tree above this ends it (evaluate.MemoryGuard): left out of the score, counted, its run directory kept (0: no cap); e5 2026-11-19: Nullkiller2's seat can loop on a rejected trade
	# The critic's daily heads (e5 for the user, 2026-11-19 20:33): 0 = today's V2/V5/V7, G2/G5/G7 and V_end; D > 0 =
	# the share's and the log value's change to the end of day +0..+D as one output matrix (critic.Critic(days)), every
	# existing consumer reading the view at days 2, 5, 7 (value_logit / growth_logit [B, 3]) as before
	critic_days: int = 0
	# The belly (critic_days > 0; the user, 2026-11-19 20:42; campaign_model/belly.py): the daily heads' loss weighted by
	# Poisson(k; B), the end output belly_end_share; B starts at belly_start and moves only by BellyRule on the critic's own
	# daily held-out (windows of belly_window updates: UP belly_step after belly_patience windows with no new best by
	# belly_new_best, DOWN to the last B when R(B_prev) rises over its best by belly_down_rise two windows running, then no
	# UP for belly_cooldown windows; never under belly_floor; at most the B whose 90% day is the critic's last)
	# The held-out reads' cost (e5, 2026-11-20: the trainer the wall since the belly): the OLD held-out (charts only) read
	# every Nth update (1 = every update; the daily one, the rule's, always every update), the old held-out's after-steps
	# pass on or off, the rows a call of both
	critic_heldout_old_every: int = 1
	critic_heldout_after: bool = True
	critic_heldout_chunk: int = 256
	# The critic path's decode (e5's profile, 2026-11-20): on CUDA the decisions' bytes as recorded to the card and cut and
	# converted there (train.wire_for + records.inputs_on_device, as ppo_update's), not the numpy decode on CPU threads
	critic_wire_decode: bool = False
	# The update's take: its rows' states from the critic's trunk this many rows a call (e5's profile, 2026-11-20: 256 a
	# call ~1,250 rows/s, 1,024 ~2,900: the eager overhead); 256 as before
	critic_take_chunk: int = 256
	# The stream's before-step reading (critic_unexplained_pool, its visible twin) every this many critic updates (e5 for
	# the user, 2026-11-20: "you can stop tracking stuff that makes us much slower"): off its updates the take's trunk runs
	# only on the rows whose states the steps read (the rivals', ~half the take), the trained rows' Phi alone for the head
	# weights. 1: every update, as before
	critic_stream_reading_every: int = 1
	# The critic's no-gradient reads (the take's states, the held-outs) through recorded CUDA graphs (e5 for the user,
	# 2026-11-20, G1; graphs.Graphs.eval, its first replay checked against the eager forward): each whole chunk at the
	# window budget (config.window_budget a row, windows_for; the all-slots graph when a chunk needs more), the bytes
	# converted inside the graph, the last partial chunk eager. The probe: +38% on the forward at the budget, exact
	critic_graphs: bool = False
	# The critic's AdamW fused (one kernel a step; the probe: 1.23 ms against 26.9 ms); the same update to float rounding
	critic_fused_adam: bool = False
	# The narrow row (e5 for the user, 2026-11-20): each kept NK2 record's int32 tensors stored in fixed narrow types
	# (records.narrow_record, narrow_types.py: ~33% of the bytes, the same values), where the game played; the trainer's
	# chunks of narrow records copied and converted narrow. A record that does not fit stays wide (counted on the line)
	nk2_narrow: bool = False
	# (with nk2_narrow) the update's trained rows kept narrow on the card from the states pass to the end of the steps (no
	# second decode), and the daily held-out narrowed once and kept on the card (no decode, no copy for its reads)
	critic_card_cache: bool = False
	# (campaign.stage "critic" and "policy"; train.keeps_cache) the card's cache kept between updates, not emptied after
	# each (learner.py, ppo_update's end: it made the card's memory go ~1 -> 20 GB every update); with
	# cuda_memory_fraction's cap and expandable_segments. Stage policy since 2026-11-21 (e5 for the user: fixed there too)
	critic_keep_cache: bool = False
	# (campaign.stage "critic") the update's work spread over the games' cycle when the trainer waits for games (e5 for the
	# user, 2026-11-20: a smoother card): a short sleep after each read chunk and each step so the update ends at ~90% of
	# the time the stream takes to bring an update's games; the same rows in the same order; nothing with no slack
	critic_pace: bool = False
	# CPU lists (Linux, "2-23" or "0,1"; e5 for the user, 2026-11-20: pinned clients stop TBB's cross-CPU waste, the CPUs
	# freed going to the trainer): nk2_client_cpus, each NK2 slot's client kept on one CPU of the list (slot i: the list's
	# i-th, round), headless.sh's ALPHA_CLIENT_CPUS; learner_cpus, the trainer's process (and the loader workers it starts)
	# kept on these. Empty: free, as before
	nk2_client_cpus: str = ""
	learner_cpus: str = ""
	belly_start: float = 3.0
	# The policy's credit at the same B (e5, 2026-11-20 07:04): Poisson day weights over our rows' daily gains less the
	# critic's daily baselines, the end share on the week of V_end, one standardization (train.belly_credit); in place of
	# the four points (credit_horizons) when on. campaign.credit_end_share: the end's share (the critic's belly_end_share)
	credit_belly: bool = False
	credit_end_share: float = 0.10
	belly_end_share: float = 0.10
	belly_window: int = 20
	belly_patience: int = 5
	belly_step: float = 0.25
	belly_down_rise: float = 0.02
	belly_cooldown: int = 20
	belly_new_best: float = 0.002
	belly_floor: float = 1.0
	# (the user, 2026-11-20 19:29: "lets not raise the poisson_parameter for some time") B is not raised while set: the
	# rule's UP never fires (its windows, its best and DOWN as before); read at every start, never saved with the rule
	belly_hold: bool = False
	nk2_game_gb: float = 2.0  # an NK2 game's own memory (its process tree) above this ends it, a counted failure, its run directory kept (0: no cap)
	nk2_keep_games: int = 0  # the first this many stream games' groups, as labelled, kept in run_dir/campaign/nk2_kept (a ridge's rows)
	# The teacher's records kept a player-day IN THE CLIENT (e5 for the user, 2026-11-20: the client encoded, copied,
	# compressed and sent ~34 a player-day for the slim to keep 2): AlphaMapAI's uniform draw of r of each day's records
	# as they come (agents/AlphaMapAI/Observe.cpp keepSlot), the rest never copied, compressed or sent; the slim then
	# keeps what arrives. 0: every record (as before). nk2_teacher_shadow (a test): every record AND the draw's, apart
	# (records.Game.shadow), so one game gives both paths
	nk2_teacher_keep: int = 0
	nk2_teacher_shadow: bool = False
	# (step 2, with nk2_teacher_keep) the client matches each request on a light encode (only what matching needs) and
	# encodes in full only the records its draw keeps (today's encode, so their inputs are today's); with the shadow on,
	# every request's light match is compared with the full one's (the summary's keep.light_mismatch, 0 expected)
	nk2_teacher_light: bool = False
	# The run's stage (e5 for the user, 2026-11-19): "critic", the critic alone on the NK2 stream (no own games, no policy
	# step, no link; an update when the stream holds a take above its floor); "policy", the policy alone on our games, the
	# critic frozen; "critic_own", the critic alone on our policy's games (the policy plays, frozen: no policy step);
	# "joint", today's update
	stage: str = "joint"
	# Stage 3, "critic_mix" (e5 for the user, 2026-11-23 21:28-21:42): the critic alone on stage A's NK2 take (nk2_rows a
	# step) plus our frozen policy's own games, one game in ten by games (critic_own_game_share, rising only on e5's word),
	# each capped at the NK2 take's rows a game; the served policy's first critic_own_heldout_games games its own held-out
	critic_own_game_share: float = 0.10
	critic_own_heldout_games: int = 12
	# Stage "joint_mix" (the user 2026-11-24 10:2x: "train both the critic and the policy, the critic can have slowly
	# increasing % of our self games"; e5's design 10:23/10:26): the policy as stage policy, then the critic as critic_mix
	# on the NK2 take and our games kept from the policy's (the same games), the share +critic_own_share_step every
	# critic_own_share_every policy updates while the NK2 held-out is under its baseline + 0.02, at most
	# critic_own_share_max; the hold rule's second crossing freezes it. The credit reads the critic's running average
	# (decay critic_ema_decay an update); a second own held-out ("rolling") renewed every critic_own_heldout_roll_every
	critic_own_share_step: float = 0.05
	critic_own_share_every: int = 100
	critic_own_share_max: float = 0.50
	critic_ema_decay: float = 0.98
	critic_own_heldout_roll_every: int = 100
	# (e5 2026-11-25 21:32, "own first": our games are the scarce side, NK2 rows the surplus) joint_mix: when the share's
	# wanted own games exceed the games kept for the critic, the critic takes every kept game and the NK2 take shrinks to
	# hold the share: NK2 games' worth = own games x (1 - s) / s, at most nk2_rows, at least OWN_FIRST_NK2_FLOOR of it.
	# False: the take as before, bit for bit.
	critic_own_first: bool = False
	joint_critic_off: bool = False  # (joint_mix's fallback, e5 2026-11-24 12:01: the critic's update off, the policy's on; the share and its schedule untouched)
	# (the user, 2026-11-24 12:1x: "What I'm against is having the same game in multiple backprops") batch_by_game: one pass,
	# the update's games in K = round(decisions / batch_size) groups of whole games, one optimizer step a group (train.
	# game_order); game_equal_weight: each game the same total weight in its step. Off: the passes as before, bit for bit
	batch_by_game: bool = False
	# (e5 for the user, 2026-11-24 16:29) the critic's take by whole games (nk2_stream.take_games) and its steps of about
	# critic_step_rows rows, each a group of whole games (train.game_groups' packing) at equal weight, one pass; False: as before
	critic_whole_games: bool = False
	critic_step_rows: int = 1024
	critic_game_equal_weight: bool = False
	# (e5 2026-11-24 18:50) the policy update's prepass reads the critic's trunk through a recorded CUDA graph (one a chunk
	# size, every new one checked against the eager trunk, eager on a failure; released after the prepass); False: eager
	critic_prepass_graphs: bool = False  # (e5 16:54) True: each game equal in its step; False: each row as today (a step's loss its rows' mean)
	game_equal_weight: bool = False
	grad_split_probe: bool = False  # (a reading, e5 2026-11-24 12:36: the policy gradient's cosine between two halves of the rows and of the games, before each update's steps)
	mix_readings_shift: str = ""  # (dry runs only: comma-separated shifts added to the NK2 held-out's successive readings, the hold rule's test; "": none)
	# The day-1 opening (the user 2026-11-24 09:4x, e5's design; arm NCO): our clients offer HIRE with our hero visiting the
	# town (the swap into the garrison, the hire, every level 1-2 creature the gold pays for into the new hero, the exchange
	# loop on the pair) and a garrison hero's MOVE / TRAVEL (the swap first): ALPHA_MAP_OPENING (play.window_settings).
	# Off: the client as before, bit for bit. Never in a teacher game (the client's teacher flag)
	opening: bool = False
	# The move scorer, step 1.2 (campaign.stage "scorer", scorer.py; the user via e5, 2026-11-22 13:19): its own Adam at
	# scorer_lr over the scorer and the policy-side tensors its loss reaches (the critic's body as copied, frozen),
	# scorer_passes over each update's pairs in minibatches of critic_batch pairs, scorer_micro pairs a backward
	scorer_lr: float = 1e-3
	scorer_passes: int = 1
	scorer_micro: int = 64
	# Phase 2's measurement games (stage "scorer"): this many campaign slots play AlphaMapAI seats following Nullkiller2's
	# advice (BattleAI's battles, as the NK2 games'), every scorer_arm_every days a player's TURN decision an arm drawn
	# uniformly (the scorer's top, a random legal option, Nullkiller2's advice: AlphaMapAI.h armEvery); never trained on
	scorer_arm_games: int = 0
	scorer_arm_every: int = 3
	# the arms drawn (of S, R, N; e5 2026-11-22: R off for a stretch if the crashes stay) and the R arm's types: drawn among
	# the legal ones of this list, the scorer arm's allowed set (END, MOVE, BUILD, RECRUIT, HIRE, ARMY, TRADE, MULTI: the
	# types NK2 plays, 500+ pairs), so R is the same option set as S with no skill; "" every type
	scorer_arm_arms: str = "SRN"
	scorer_arm_types: str = "0,1,2,3,4,5,7,13"
	# (e5 for the user, 2026-11-22 18:07: "the real test") the scorer as a player against Nullkiller2 on the run's eval path
	# (eval_own_set, eval_own_replicates): the prior-only start policy (scorer_eval_prior's, the path's baseline) once,
	# then the served scorer at once and every scorer_eval_every scorer updates; 0 = none
	scorer_eval_every: int = 0
	# (e5 for the user, 2026-11-22 18:2x) the previous action's inputs at the pairs' critic reads (scorer.critic_targets):
	# "neutral" (a first decision's values everywhere, the day count s's on both rows), "neutral_own_today" (the same,
	# every row its own day count: s' its s's + 1; the day count kept true cannot leak the action, it rises by one whatever
	# was played; the neutral-input read: the frozen count was the live rule's sag, -0.0016 -> +0.0007), "carry" (s as
	# recorded, s' given s's), "recorded" (the action shows: the read's calibration reference)
	scorer_target_rule: str = "neutral"
	scorer_eval_prior: str = ""
	# (e5 for the user, 2026-11-22 19:4x: the scorer shown what the critic thinks of its own moves; PREPARED, the user's
	# ruling pending: NK2 games only since 13:10) the S-day arm's steps (scorer_arm_arms with "D": the scorer plays a
	# player's whole day in the measurement games) kept in a ring of the newest scorer_own_ring pairs, every 10th S-day
	# held out for the own-step ruler; an update takes min(scorer_own_share x its pairs, the ring's) of them, each once
	scorer_own_share: float = 0.0
	scorer_own_ring: int = 20000
	# (phase 2.1, the user 2026-11-22 21:06: "start phase 2.1 now, raise the play by policy %, the policy and scorer are
	# trainable, the critic is not") the measurement games: NK2's view off at the model's inputs (ALPHA_MAP_NK2_INPUTS 0,
	# as the NK2 stream's rows have it; the advice still asked for N, M and the followed days); the share of arm days that
	# are S-days from scorer_sday_share, +scorer_sday_step an update, past scorer_sday_free only while the S-days' TURN
	# decisions a day (a 5-update mean) are under scorer_sday_loop, held (never lowered) otherwise; the arm window's regime
	# (a change empties it: rows of another input regime never pooled); the guard: the averaged weights' same-day fit on
	# the never-seen held-out, a 5-update mean worse than its level at the start by more than scorer_guard_rise: the own
	# share halved and the ramp held
	scorer_view_off: bool = False
	scorer_sday_share: float = -1.0
	scorer_sday_step: float = 0.01
	scorer_sday_free: float = 0.25
	scorer_sday_loop: float = 64.0
	scorer_arm_regime: str = ""
	scorer_guard_rise: float = 0.05
	# (phase 2.1's restart 2, e5 for the user 2026-11-22 21:06) the served scorer as a sampled policy: logit = the policy's
	# prior + g x the scorer's mix score centred under the prior, g set each update so the policy's mean entropy on the
	# update's own-step rows is scorer_entropy (0: the argmax, the S arm's reading; one switch for the S arm and S-days:
	# the client asks the same served name for both)
	scorer_entropy: float = 0.0
	# (the entropy the target is on: "types", the type's choice alone (the loop's axis; Mac tests 2026-11-22 21:4x: "all",
	# with a table's entries, met the target through MOVE's entries and left the type near-certain: the loop stayed), or
	# "all" (the type's plus each table's the scorer tells apart)
	scorer_entropy_scope: str = "types"
	scorer_tilt: str = "types"  # (e5 for the user, 2026-11-23 01:2x: the sampled policy's tilt: "types" (every type and scored table) or "move_entries" (the prior's type untouched, MOVE's entries + scorer_entry_gain x the scorer's entry score, other tables the policy's own))
	scorer_entry_gain: float = 500.0  # ("move_entries": MOVE's entry gain, fixed: no bisection)
	recruit_offer: bool = False  # (e5 for the user, 2026-11-23 04:1x: RECRUIT's type offer in BUILD's form, the worth it buys at Φ's creature values as a logit less its trades' charge; off: the forward bit for bit as before. The learner's own model; an eval arm R sets it in its served state)
	move_plain_group: bool = False  # (e5 for the user, 2026-11-23 05:1x: a hero window's plain tiles counted together as one MOVE option, each less log(their number) on its prior; off: the forward bit for bit. The learner's own model; an eval arm sets it in its served state)
	travel_other_group: bool = False  # (e5 for the user, 2026-11-23 06:1x: a hero's TRAVEL areas with no counted object, fully revealed, counted together as one option; off bit for bit; the learner's own model; an eval arm sets it in its served state)
	scorer_e_switches: str = ""  # (e5 for the user, 2026-11-23 06:2x: the start-policy switches the E days' served policy ("scorer_sampled") carries, comma-separated: recruit_offer, move_plain_group, travel_other_group; "" none, as before; the D days' argmax untouched)
	prior_preset: str = ""  # (e5 for the user, 2026-11-23 11:5x: scorer.PRESETS' name every served name of the scorer stage carries ("scorer", "scorer_sampled"); "": as before)
	scorer_eval_pool_arm: str = ""  # (the evals: this arm (learner.ARM_SWITCHES, e.g. "W5"), replicates 0..eval_own_replicates-1, every scorer_eval_every scorer updates; its line pooled over every eval so far against scorer_eval_pool_base's stored games)
	scorer_eval_pool_base: str = ""  # (the stored arm the pooled line pairs against, e.g. "H5")
	scorer_preset_check: str = ""  # (a stored served_state.pt the preset's served policy, without its tilt, must reproduce bit for bit at the first update (gate P5); its folder's records the decisions)
	scorer_eval_only: bool = False  # (e5 for the user, 2026-11-23 08:3x: no training: the scorer stage resumes its checkpoint read-only and plays the arms of scorer_eval_arms in order, each one evaluation (eval_own_replicates replicates), the paired lines against the stored arms)
	scorer_eval_arms: str = ""  # (the arms, comma-separated, of ARM_SWITCHES: P, R, X, X2, Y1, ...)
	scorer_eval_x2: bool = False  # (the evals: P, X and X2 (= X + travel_other_group): X r1 if not played, X2 r0, X2 r1, then P, X, X2 a replicate; the pooled X - P, X2 - P, X2 - X)
	scorer_eval_xpr: bool = False  # (the evals: arm X (the prior + recruit_offer + move_plain_group), arm P (the prior alone), arm R (the prior + recruit_offer): X r0, P r1, X r1, R r1, then P, X, R for r2, r3, ...; an arm's replicate already played skipped; the pooled X - P and R - P)
	scorer_eval_rp: bool = False  # (the evals: arm R (the prior alone with recruit_offer) and arm P (the prior alone), R r0 first (P r0 played), then P r1, R r1, P r2, ...; every scorer_eval_every; the pooled paired R - P)
	scorer_eval_tilt_arms: bool = False  # (the evals alternate arm W (scorer_tilt's policy at scorer_entry_gain) and arm P (the prior alone, a vanishing gain), each every 2 x scorer_eval_every, both on one replicate before the next)
	scorer_gain_max: float = 0.0  # (e5 for the user, 2026-11-22 23:4x: the sampled policy's gain capped (0: none); 250 about the NK2 rows' level, a merit of 0.004 one logit: at g 1,011 on flat own E rows the sampled day was the argmax of noise)
	# (restart 2, e5 for the user 2026-11-22 21:5x) a D day (the argmax: the probe of the scorer's worst overestimates) ends
	# at its scorer_dcap-th TURN decision (forced, flagged; 0 no cap); the loop gate: the share of D days at the cap (a
	# 5-update mean) under scorer_dgate_capped and their mean steps under scorer_dgate_steps; past scorer_sday_free the
	# D days held at scorer_dshare_max of player-days (E days the rest) unless the gate holds
	scorer_dcap: int = 0
	scorer_dgate_capped: float = 0.2
	scorer_dgate_steps: float = 48.0
	scorer_dshare_max: float = 0.125
	scorer_eval_sampled: bool = False  # (e5 for the user, 2026-11-22 23:5x: the eval plays the SAMPLED policy, "scorer_sampled" at the capped gain, folder eval_sampled/; no prior baseline, the argmax's off)
	scorer_eval_first_own: int = 0  # (the first sampled eval only after this many updates with own rows since this start)
	scorer_eval_hold_slots: int = 0  # (while a scorer eval plays, this many measurement slots held free; 0: every slot, as before)
	scorer_eval_hold_arms: bool = True  # (no new measurement game starts while a scorer eval plays: the PC's cores)
	# The credit of four points (e5 for the user, 2026-11-19: "we want to at the very least ensure an average effect for
	# each 2/5/7/end day points"): each horizon's credit (the share's real change less its baseline, mixed with the log
	# growth's by today's w(day)), and the end's (the week of V_end, labels.end_advantages), each standardized over the
	# rows that have it, then A = the sum of the row's known points at credit_horizon_weights over those weights' sum,
	# standardized as before; the action price on the 7-day point. end_week_share and the end credit's weight unused.
	credit_horizons: bool = False
	credit_horizon_weights: tuple = (0.25, 0.25, 0.25, 0.25)  # (2, 5, 7 days, the end)
	# The baselines fitted each update (train.calibrated_baseline): b = alpha + beta x the forecast, beta in [0, 1], per
	# term and horizon, in place of the trust (share) and the whole forecast (growth). Off: today's forms at each horizon
	# A mode (e5 for the user, 2026-11-19 19:11): "none" (today's forms), "growth" (the three growth terms fitted, the share
	# terms on the trust), "all" (all six fitted); true/false read as all/none (train.calibration_mode)
	credit_calibrated: str = "none"
	# The four points' effects made equal by construction (e5 for the user, 2026-11-19 19:39; train.four_point): effective
	# weights so each point's rms share of the advantage is its weight's share; stage B's line sets it
	credit_equalize: bool = False
	credit_gate_ratio: float = 1.2  # (the policy's first update: an uncalibrated baseline's variance ratio above this stops the run)
	credit_gate_min_games: int = 30  # (credit_belly's gate, a bootstrap over games: a cell known in fewer games printed, not judged; e5 2026-11-21)
	# One init (the user, 2026-11-19): a new run's critic body set to the policy's own tensors at construction
	critic_body_from_policy: bool = False
	# Stage B (campaign.stage "policy"): the critic frozen (no step: its baselines and the link's targets only); at the
	# stage's start, before its first game, the policy's shared layers set to the critic's and link_map at the identity
	policy_body_from_critic: bool = False
	# The heads-only step (the user, 2026-11-22 09:05: "one where we only train the heads but fast 1e-3 while the body is
	# frozen as the same weights as the critic"; e5's design 09:06/09:12): in stage "policy", the policy's tensors the
	# critic's trunk uses (heads_only.frozen_names: the critic body's modules but the policy's own heads, and link_map)
	# take no gradient and are not in the optimizer, so they stay the critic's; every other policy parameter trains
	policy_heads_only: bool = False
	# GATE R (e5 for the user, 2026-11-23 15:28 / 21:30: a stage's start gate against an INDEPENDENT record): an eval folder of
	# the adopted arm's (records_v*/game_*.pkl); at the stage's start, after the copy, every ramp and the preset, a fresh model
	# from the policy's state (as the server loads it) on our seat's stored decisions: each chosen action's log-probability
	# against the one its game recorded, the start stopped above policy_start_record_max; "" none
	policy_start_record: str = ""
	policy_start_record_max: float = 1e-5
	policy_preset_check: str = ""  # (stage policy: an eval folder whose stored records GATE P6 reads: the training forward = the served preset, != the bare prior)
	policy_train_extra: str = ""  # (stage policy with policy_heads_only: frozen-set parameters trained anyway, comma-separated: the user's learnable prior scalars, e.g. "features.force_loss,features.hall_bonus", e5 2026-11-23 12:4x)
	# Stage D (the user, 2026-11-19: "kill the optimizer and train both togather"): a mark; at a start whose checkpoint has
	# another (or none), both networks' Adam moments fresh and the KL control's lr_scale back to 1, the mark saved so a
	# restart does not reset again. "" never
	reset_optimizers: str = ""
	link_before_again: bool = False  # (model_v2.link_before_again: the link reads the state the critic's trunk reads)
	# Our rows' weight in the critic's loss balanced toward parity per step with the NK2 store's (e5, 2026-11-18: their
	# pre-clip gradient norms 0.05-0.08 against 1.2-1.3, our rows ~1.3% of the critic's movement): learner.balance_critic_own
	critic_own_balance: bool = False
	critic_own_cap: float = 32.0  # its weight's most (e5, 2026-11-18: ~4 if v49-v53 say too few own games fitted harder are the spikes' cause)
	# What the share heads V2, V5, V7 forecast (the model's "value" output; V_end is our share at the end either way):
	#   "share"   our share of all empires' value VALUE_OFFSETS days on (from 1 / players)
	#   "change"  how much the logit of that share changes by then (labels.share_change_labels; the user's design,
	#             2026-10-31: our log growth less the others', so their value hidden from us cancels), from no change.
	#             The ladder grades them on real outcomes only, and the horizon and mix credits refuse it (they read
	#             the heads as shares); the attributed credit reads the growth heads
	share_target: str = "change"  # (the default since 2026-11-01: what runs)
	# Each value head's loss weighted inversely to its targets' running variance (train.head_weights: the heads' total
	# kept, ramped in over HEAD_SCALE_RAMP updates): V_end's loss at a constant prediction was 35-100x a share-change
	# head's (2026-11-02)
	head_scale: bool = False
	# What head_scale weighs each head by (step 7, 2026-11-06): "residual", 1 / the running mean of its fresh excess loss
	# (train.head_weights' residuals; the heads that learn get more of the shared layers, the ones whose residual is large
	# less), ramped in over HEAD_SCALE_RAMP updates from the variance's weights; "variance", 1 / its targets' running
	# variance (swung with the batch's label spread: the share weights 6 to 9.8 update to update)
	head_scale_by: str = "residual"
	# The value heads' weights held from this version on (0: off), as loss_shares_freeze holds the terms' (the user,
	# 2026-11-13: no automatic weight moving on V): the weights the update at that version used, kept in the checkpoint
	head_scale_freeze: int = 0
	# The privileged critic (2026-11-06, the user's call on AlphaStar's lesson; model_v2.PrivilegedCritic, the user's
	# design of 2026-11-07): the share heads' and V_end's logits corrected from the other players' own critic states
	# (max-pooled) and our true share now, training only, learned on top of the critic (its inputs detached: the
	# critic, the trunk and the policy train as without it). privileged_critic: it learns and its fit is logged
	# (eval/campaign_value_unexplained_privileged); privileged_credit: the schedule credit's baselines V7 and V_end are
	# its, a lower-variance advantage (still unbiased: no baseline depends on the action), switched on once its fit is
	# clearly better
	privileged_critic: bool = True
	privileged_credit: bool = False
	# SET ASIDE (the user, 2026-11-09): step_credit, step_price and step_class_correction change nothing, train.ppo_update's
	# call of train.step_credit is commented out ("I do not want any value on actual steps, only on day+2/5/7"; to be
	# measured apart later). The policy's schedule credit stays the 7-day outcome alone. Kept for that measurement:
	# The schedule credit's step (the 2026-11-09 audit; train.step_credit): each term its forecast's step to the player's
	# next turn decision that day (growth: log Φ + G7's; share: V7's change as the baseline scales it) + s x the rest of
	# the week, s = 1 - (1 - outcome_share_min) x the forecast's trust (G7's grade_trust; the share's own fit this update,
	# train.forecast_trust); the step alone where the 7-day outcome is unknown. Replayed on 8 joint7 games (v2482,
	# scratchpad audit/c5.py): the advantage's std 0.081 -> 0.042, its variance shared a player-day 98.1% -> 90.6%,
	# credited rows 82% -> 99%; each action type's mean credit in the advantage's own std stays where the outcome alone
	# had it (RECRUIT -0.22 -> -0.19, UPGRADE +0.14 -> +0.08, BUILD -0.01 -> +0.07, an exchange's MULTI +0.01 -> -0.00):
	# it does not teach recruits or upgrades away. (The recruits' -733 of Φ is not Φ's price of a recruit: 149 of 591
	# were paid by the market's trades, AlphaMapAI::payByTrades, 5,500 of resources for 655 of troops; one paid in gold
	# loses the unled share's 4.7%. An upgrade loses 36 of Φ; its step's -0.0070 is G7's forecast.)
	step_credit: bool = False
	# What a decision costs in the step credit (log Φ; END and a question nothing): a useless action's step is ~0, which
	# is right and no reason to stop; this is. 2e-4 is 30 gold of a 150k empire, a tenth of a small pickup's step; the
	# mean MOVE's own step is 6.5e-4, a BUILD's 7e-3. On the decision that made it, not in the day's labels (step_credit)
	step_price: float = 2e-4
	# The step credit's class correction (train.step_credit's classes): each action type's mean rest of the week added
	# back, so its mean credit is the outcome's whatever G7's habits right after such a decision. Off: in the replay it
	# doubles every type's mean credit in the advantage's std (the noise halves, the means stay: RECRUIT -0.22 -> -0.44),
	# and a type's mean rest is its days' as much as its own (recruits are made on the week's first day: the outcome less
	# the forecast BEFORE the day's actions is -0.009 on days with a recruit, +0.006 without). For when campaign_step/*
	# shows a type taught by a habit of the forecast's
	step_class_correction: bool = False
	# The teacher's KL (AlphaStar's KL to its supervised policy, 2026-10-31: 1,020 -> 1,400 Elo in its ablation): each
	# decision's KL(teacher || model) over the action type and each type's table (train.teacher_kl), at this weight in
	# the loss, the teacher a frozen imitation of Nullkiller2 (imitate.py's bc_latest.pt: teacher_checkpoint). It keeps
	# what the teacher does (attacks among it: self-play never attacks, 2026-10-27) unless the games' credit pays to
	# leave it. 0: off
	teacher_checkpoint: str = ""
	teacher_kl: float = 0.0
	# With a model teacher (teacher_checkpoint) its KL alone is the teacher's loss (e5 for the user, 2026-11-22 12:37: the
	# user rejected Nullkiller2's choices as a teacher; a model of our own action space instead): Nullkiller2's advice
	# cross-entropy is still computed (teacher_ce, the agreement readings) but not added to the loss. False: both at the
	# teacher's weight, as before
	teacher_model_only: bool = False
	# Nullkiller2's advice (agents/AlphaMapAI/Advice.cpp; the user, 2026-10-31: "a real teacher"): the chance a training
	# game's turn decision is also asked of a Nullkiller2 in the same state; the update adds the cross-entropy of the
	# model's probabilities toward its choice on those decisions, at the teacher's weight (teacher_mix "score": dominant
	# while it is much better, small once we are; teacher_kl before the first evaluation). 0: off (the default). Each
	# advice is ~15-30 ms of a game's CPU
	nk2_advice: float = 0.0
	# The teacher's loss (the user, 2026-11-11: "get rid of the teacher"). False: Nullkiller2's advice, where it is asked
	# for, reaches no weight (its cross-entropy at weight 0 in every update, its share of the gradient 0); its agreement
	# and cross-entropy are still logged (teacher_agree, teacher_ce), and its plan stays the foresight's label. What it
	# knows comes in as inputs instead (schema 19's candidates: views.candidate_tables). Measured that day at v3045 on
	# the eval's 48 setups, three replicates side by side: playing its matched advice 0.813 against our own choice's
	# 0.520, after 3,000 updates of this loss at 60% of the shared layers' gradient had brought our choice to its
	# advice at 24% of the decisions; a 51-weight readout of our own known features recovers two thirds of what the
	# loss put into the policy, the plan head's prediction most of the rest
	nk2_teacher: bool = True
	# Nullkiller2's preference among its candidate tasks as a prior on MOVE's and TRAVEL's entries (schema 19; needs
	# nk2_inputs in the games): the logits its best candidate at the plan's tier adds to the entry it goes through, and
	# a gather-tier fallback's best (a hero the plan's tier says nothing about). 0: off, the model as before. Set into
	# the model's buffers at every start (learner.set_advice_prior), which the checkpoints and the servers carry; the
	# sizes are chosen by paired tests (campaign_model.paired_eval with ALPHA_NK2_PRIOR, ALPHA_NK2_PRIOR_FALLBACK)
	nk2_prior: float = 0.0
	nk2_prior_fallback: float = 0.0
	# Nullkiller2's own choice at the decision as a prior (schema 19's g_nk_action, g_nk_index; needs nk2_inputs): this
	# many logits on the entry it would play now, inside its table and on its type's score. 0: off. At a large size our
	# choice is its choice (b1's follow test: +0.29 +- 0.06 on 144 paired games); the size is chosen by paired tests
	# (ALPHA_NK2_LABEL), and the model learns where to leave it (the gain on it, 1/4..2, and everything it reads)
	nk2_label_prior: float = 0.0
	# Nullkiller2's own choice followed at this chance (0..1; needs nk2_inputs; 0: off): the games' policy is
	# rho x (its choice) + (1 - rho) x (our own policy), exactly (model_v2.CampaignModelV2.follow), rho learnable
	# around this start. Our policy is trained on what it chose itself; its choice is the model's input everywhere
	nk2_follow: float = 0.0
	# The advantage head (model_v2.AdvantageHead; stage 1, 2026-11-11: it only learns, the policy reads none of it): its
	# squared error against the update's advantage (as the policy term takes it) on the rows the policy credits, at
	# this weight. One update's 14 games give the policy no direction, while a regression averages over every game:
	# on 192 recorded games a day's share of followed choices predicted the 7-day share change (slope +0.0124 +- 0.0023).
	# 0: off, nothing computed (the update as before, bit for bit)
	adv_weight: float = 0.0
	# Predicting Nullkiller2's planner (nk_predict.py, model_v2.NkPredictHead; stage 1, 2026-11-11, the user: "this is an
	# auxiliary loss, we can have it if it helps"; the planner to leave serving later): the head's loss at this weight, from
	# a blind pass of the trunk (the planner's fields absent, the memory at its start) on 1 / NKP_ROWS of each forward's
	# rows, its own weights alone (value group); its fit on the prepass's rows each update (nkp_*). Nothing reads the head.
	# 0: no blind pass, nothing computed: the update as before, bit for bit
	nk_predict_weight: float = 0.0
	# nk_predict's step on every this-many'th micro-batch only (deploy 63's PC check: the blind pass on every micro-batch
	# made the update 1.41 times as long): its own recorded step (the blind pass on the micro-batch's first 1 / NKP_ROWS
	# rows, the head's loss and backward), the main step untouched; its fit read on the prepass's first NKP_PREPASS chunks
	nk_predict_every: int = 4
	# Our own policy reads the advantage head (stage 2a; model_v2's decide): this many logits a unit of its prediction
	# (the update's advantage in sd units: soft policy iteration's 1 / beta), its table terms clipped to +-3 and centered
	# on their mean under our own policy, its type term clipped to +-3, all before the follow mixture; x a learned gain
	# (1/4..2). 0: off, the model as before, bit for bit. Set into the model at every start (learner.set_advice_prior);
	# ALPHA_ADV_GAIN for a paired test. Turned on only once adv_ev on fresh rows has held above 0 (stage 1's reading)
	adv_gain: float = 0.0
	# The auxiliary head (model_v2.AuxHead, aux_head.py; the user 2026-11-24 10:2x, e5's design): its labels from the
	# labeler, its loss in the policy's micro-batches, its own Adam at aux_lr (no clip or group shared with the policy's;
	# e5 10:26: 3e-5, the user's ceiling). It only learns: nothing reads it. False: none of it (the model as before)
	aux_head: bool = False
	aux_lr: float = 3e-5
	# The update's advantage standardized within each kind of game (own games and the rest: config.nk2_choice_games), for
	# the policy term and the advantage head alike, rather than pooled. Pooled, the own games' advantage came out at a
	# fifth to a half of the others' spread (v3154-3157: 0.20-0.60 against 1.09-1.39), so their rows pushed our own policy
	# with that much less weight. False: pooled, as before (bit for bit); an update with one kind only is pooled either way
	adv_by_kind: bool = False
	# The town guard (bundle 60; model.CustomFeatures.town_guard_cost): this many logits a unit of value_logit(the expected
	# loss a hero adds to a threatened town of ours by leaving it with too little) on that hero's MOVE and TRAVEL entries,
	# x a learned gain (1/4..2); exactly 0 unless Nullkiller2 sees a threat reaching the town by tomorrow. Our own policy
	# only (the follow mixture's part is untouched); no masking. 0: off, the model as before, bit for bit. Set at every
	# start (learner.set_advice_prior); ALPHA_TOWN_GUARD for a paired test
	town_guard: float = 0.0
	# The economy and BUILD (e5 for the user, 2026-11-12; features.economy_features and build_features, model.
	# CustomFeatures.build_prior): the economy's bounded views into the global token and the value heads, each BUILD
	# entry's views into a situational part (0 at the start), and BUILD's fixed prior (what a building adds to income and
	# growth, the unlock share, each faction's own bias). 0: off, the model as before, bit for bit. ALPHA_BUILD_ECONOMY
	# for a paired test
	build_economy: float = 0.0
	# The credit's horizon by segments (bundle 60; e5's design from 6,424 own-policy player-days: the share-change surprise's
	# spread is 0.050 at 2 days, 0.074 at 5, 0.087 at 7, and what happens in 2 days persists, slope 0.95, so the 7-day
	# credit is the 2-day one plus 2.4 times its variance added in days 3-7). On: the schedule credit is surprise(0-2) +
	# k5 x surprise(2-5) + k7 x surprise(5-7), each segment that window's real change (share and growth alike) less the
	# heads' forecast for it (V2; V5 - V2; V7 - V5); k = each long segment's measured signal fraction, an empirical-Bayes
	# shrinkage (learner: credit_evidence over the recent updates, faded, of each segment's surprise after each action type
	# against the player's other decisions; F the between-type variance of those gaps over their sampling variance, over
	# the types with enough players; k toward max(0, 1 - 1/F) by 0.05 an update, from 0, at most 1). It sees only what
	# depends on the action TYPE, so it errs low (the conservative side). With k near 0 the credit is the 2-day one plus
	# the end credit: the user's "noisy but safe" floor. False: the 7-day credit as before, bit for bit
	credit_segments: bool = False
	# Its TRADE advice taught too (False since 2026-11-04: the user's rule, every trade is dumb unless it buys what could not
	# be bought without it; ~94% of its trades bought nothing that day, and 54% of ours came where it advised one)
	nk2_trade_advice: bool = False
	# Its advice that schema 16's matcher newly reads taught too (False until its label mix is measured: a new label class
	# the model gives ~0 is how 2026-11-05's collapse started): ARTIFACT, MULTI's SPLIT_SINGLES, MERGE_ALL and
	# GARRISON_SWAP, ARMY within one army or all but one moving (ONE's second half), a whole stack legal only as a swap
	# (train.swap_only_moves: its labels and accepted entries). Its other ARMY moves between two armies, and their target
	# slots, are taught as before
	nk2_new_advice: bool = False
	# Nullkiller2's GATHER advice (Advice.cpp visitAgain, the games' ALPHA_MAP_GATHER_ADVICE=1): its visit again of the
	# town its hero stands in, which takes the garrison's troops for it and nothing for us, as our GATHER's label, at
	# this weight in the teacher's cross-entropy (0: not taught, nor asked of the games: supply's campaign_settings). It was its advice at 752 of
	# its 10,781 calls in 8 joint7 games (7.0%), matched to nothing; a GATHER was legal at 3,621 of their 7,577 turn
	# decisions and our model chose it once. Not 2026-11-05's GATHER (accepted wherever legal: the emptied towns, eval
	# 0.265, 28 of 48 players out): the label only where its plan takes those troops now, nothing
	# accepted beside it, MULTI pushed down at every other turn label as ever. A small weight first (train.advice_weights;
	# 0.1 to start): on 8 maps x 14 days of v2501 with the label on (313 labels, 7.1% of the taught advice, 139 pickups
	# asked for) our model gave it 0.00003 (the median; never chose it, and left the town without the troops at 92% of
	# them), so teacher_ce is +0.60 at once at 1.0, +0.31 at 0.5, +0.13 at 0.2, +0.06 at 0.1 (2026-11-05's rule: a jump over
	# +0.3 means stop). The label's span is both families' (train._teacher_span: the hero's moves pushed down there)
	nk2_gather_weight: float = 0.0
	# GATHER's return (2026-11-11): nk2_gather_weight reached in a straight line over this many updates from the first update
	# with it (CampaignLearner.gather_weight_now: 1 / ramp of it at that one), the start kept in the checkpoint so a restart
	# goes on; 0: at once (as before). The games ask Nullkiller2 for its GATHER advice from the first (nk2_gather_weight > 0)
	nk2_gather_ramp: int = 0
	# Nullkiller2's labels into the night (2026-11-11, train.night_dropped): a label is left out of the teacher's
	# cross-entropy (weight 0) where the night terms price its entry more than nk2_night_drop_logit below staying (MOVE's
	# tile_shift, TRAVEL's logits less its prior) and the hero's night there reads nk2_night_drop_reading or more
	# (tile_night; at a TRAVEL's stop features.night_danger). In self-play its labels sat on such priced entries 6.7% of
	# the time against our policy's 2.7% (expected, v3003; 4,000 advised turn decisions), and across v2839-v3003 the
	# weights drifted toward them (P(penalized) on a fixed sample 0.07 -> 0.13, the priors' own effect unchanged); at a
	# reading of 0.6 our heroes are lost 37% of nights, 77% at 0.9. The share of the advised labels dropped is logged
	# (night_dropped). False: every label as before
	nk2_night_drop: bool = False
	# The value valves (2026-11-11; the user: a change that improves the games worsens V for a while, and V's noise then
	# moves the policy, which shares its layers): r_v, the fresh value loss's median of its last 7 readings over an EMA of
	# it (50 updates: a jump counts, a new level is absorbed), drives value_valve (the value terms' gradient into the shared
	# layers x s = clip(1 / r_v, 0.1, 1): V re-fits on its own layer at full rate, the trunk's direction shielded) and
	# kl_valve (the KL control's target x clip(1 / r_v, 0.25, 1): the policy's movement capped while V re-fits; the values'
	# group stays outside lr_scale), each moved at most x1.25 an update (learner.valve_step). In the GATHER collapse
	# (v2736-2839) the value's share of the shared layers' gradient was 0.16 (0.05 calm) and the KL sat at its target. If
	# loss_shares were on, its balancing would raise the value's weight against value_valve. False: as before
	value_valve: bool = False
	kl_valve: bool = False
	# The value terms' gradient into the shared layers at a fixed scale (e5 for the user, 2026-11-13: "a V loss on the last
	# hidden state, weaker than now"): from version value_shared_from on, the model's value_valve is max(value_shared,
	# 1.25 ** -(version - value_shared_from + 1)) (learner.value_shared_now: a function of the version alone, so a restart
	# mid-ramp continues it): 0.8 at its first update, value_shared from the 7th at 0.25. The value heads' own layer
	# (value_hidden and the read-outs) learns at its full rate on the real outcomes. 1.0: as before, bit for bit. Not with
	# value_valve (a config error at the start)
	value_shared: float = 1.0
	value_shared_from: int = 0
	nk2_night_drop_logit: float = 1.0
	nk2_night_drop_reading: float = 0.6
	# MULTI inside an exchange's teacher span (train.TEACHER_SPAN_MULTI; the 2026-11-09 audit's M3): every exchange label
	# pushes down the multi-actions it does not accept (TAKE_BEST into the hero that keeps nothing, TAKE_BEST_FAST, ...).
	# Outside it (False) none is ever pushed: after a meeting Nullkiller2 advised, our first exchange choice was its
	# delivery in 35%, TAKE_BEST_FAST in 40%, TAKE_BEST into the visitor in 18%
	exchange_span_multi: bool = False
	# The same only at the exchanges a move of Nullkiller2's advice opened (train.advised_exchanges): there its label is
	# the delivery its plan asked for, the hero met getting the army (Advice.cpp's meeting fixes), and the TAKE_BEST it
	# accepts is that delivery in one decision; an exchange our model walked into on its own keeps the old span (its
	# label there is a rule of ours, Nullkiller2's ranking of the two heroes). exchange_span_multi's all at once was
	# 32% of the decisions pushed off the multi-actions they are nearly all of (the 2026-11-05 collapse's shape). On the
	# meeting fixes' 8 maps x 14 days (v2501): teacher ce 1.668 as it is, 2.358 with exchange_span_multi, 1.697 with
	# this (52 of the 1,015 taught exchange rows; their ce 0.007 -> 2.26: our model's MULTI there is not the delivery)
	exchange_span_advised: bool = False
	# The KL a decision is kept near (0: teacher_kl stays the weight): after each update the weight is x1.5 when the
	# update's teacher KL was over 1.5 x this, /1.5 when under 1/1.5 of it (the PPO KL control's rule), within 0.01..10.
	# PPO moves the policy ~target_kl an update, in a random direction where the credit is noise: unanchored, the clone
	# would walk nats away from the teacher in a day (~430 updates); a fixed weight is a guess at once too weak there and
	# too strong where the credit is real
	teacher_kl_target: float = 0.0
	# "score" (the user, 2026-10-31: while the teacher is much better than us its loss dominates; when we are better it is
	# small, not 0): after each evaluation against Nullkiller2 the teacher's share of the loss is lambda = clip(1.2 - score,
	# 0.05, 0.95), its weight lambda / (1 - lambda) (PPO's 1); teacher_kl is the weight until the first evaluation
	teacher_mix: str = ""
	# The loss shares (learner.LOSS_TERMS; the user, 2026-11-02: each loss a sane share of the gradient, the teacher's by how
	# good we are, policy and value never under 10% each): each term's weight set from its running gradient norm on the
	# shared layers (GradNorm's balance in closed form) so the terms get their shares (learner.loss_shares); off: the
	# teacher at its weight (teacher_mix), the others at 1
	loss_shares: bool = False
	# The loss shares' weights frozen from this version on (step 3; 0: never): measured and logged still, no longer moved.
	# The balancer gave the policy's mostly-noise gradient (noise scale 300-6,000 decisions, at 4,096 a step) its share by
	# norm, and moved with the trust and the KL control on one ~10-update time constant through 19 restarts in 19.5 hours
	loss_shares_freeze: int = 0
	# The value-loss guard (learner.value_jump; the user, 2026-11-10: on a jump of the campaign's value loss the learning
	# stops at once): the updates are held once the fresh value loss's median over the last 7 updates stands this many
	# times above its calm level (0: off). A restart lifts the hold
	value_jump_stop: float = 3.0
	# The guard's memory starts at this version (0: all of progress.csv's). A hold says "stop and look", not that the
	# change is bad (the user): when the look finds the games sound and the loss's new level theirs (armies on heroes
	# decide more in a battle: the shares move further in a day, the same critic's loss with them), the restart names
	# the version it goes on from, and the guard judges again once it has 57 readings from there. Never set at a
	# deploy to keep the guard quiet through it: only after a hold was looked into
	value_jump_from: int = 0
	label_weights: tuple = (1 / 3, 1 / 3, 1 / 3)  # of the shares at VALUE_OFFSETS (labels.py)
	decision_price: float = 1e-4  # share points per turn decision
	# Evaluation against Nullkiller2 (evaluate.py): our models in one seat, Nullkiller2 in the others
	eval_minutes: float = 60.0  # 0: none
	# The evaluation's games at a lower priority than the training's (niceness 10): they take the CPU the training leaves
	# (the user, 2026-10-31: no slowdown from evaluations; at 0 they took it first, ~50 minutes an evaluation)
	eval_niceness: int = 15
	# 2, 3 and 4 players in turn (the setups of before, so paired comparisons go on).
	# 24, not 48: since the games have taverns and dwellings (vcmi 47c9d57eb) and hires pay, a game has ~4.5x the
	# decisions (2-4 minutes, 24 at once), and 48 of them held the machine for most of 20 minutes an hour
	eval_games: int = 24
	eval_parallel: int = 24  # games at once (a VCMI client each, next to the training's)
	# The split evaluation (the user, 2026-11-11; evaluate.plan): eval_own_games setups played with Nullkiller2's own choice
	# hidden (our own policy: score_own, what it is judged by), eval_follow_games of them with it shown (score_follow,
	# paired with OWN on those). 0: every eval_games setup with it shown, as before. The run: 32 and 16 (48 games, as before)
	eval_own_games: int = 0
	# OWN's setups: every this-many-th of the first eval_own_games (the user via e5, 2026-11-18: "evals before that are
	# mostly a waste of time, so they can be smaller": 48 and 4, the 12 setups 0, 4, ... 44, 4 games each of 2, 3, 4 players)
	eval_own_every: int = 1
	# OWN's setups by name, over eval_own_every (evaluate.EVAL_SETS): "rep12" the representative 12 (e5 for the user,
	# 2026-11-18: every fourth was the hard quarter, v1 0.000 and v11 0.066 there against 0.144 / 0.141 on the 48),
	# charted as eval_rep12/ from v1 and v11 recomputed on its setups; "" the setups by eval_own_every
	eval_own_set: str = ""
	# OWN's setups each played this many times an evaluation (e5, 2026-11-22: a 12-game eval reads +-0.08, the start
	# policy 0.125 and 0.204 in two of them; more games on the SAME basis): replicate r of a setup plays its map with the
	# game's seeds moved (evaluate.replicate_seed; replicate 0 the setup's own, as every evaluation before)
	eval_own_replicates: int = 1
	eval_follow_games: int = 0
	eval_days: int = 56  # (the score at day 28 is logged too: score_d28)
	# The campaign model samples, as in training (seeded per game and seat: AlphaMapAI's ALPHA_MAP_SEED_<COLOR>). Greedy
	# (2026-10-29) was a policy never trained or played: its argmax over the move table is often a neighbouring tile and
	# from there the tile it came from, so heroes walked back and forth a tile at a time until their movement ran out
	# (95% one-tile moves, 88% back onto a tile of that day; sampled: 19% and 2%) and the eval measured that
	eval_temperature: float = 1.0
	eval_size: int = 36  # its maps' side: 36 (the kept eval_maps); another size is generated here and scores into eval_<size>.csv, never eval.csv
	eval_seconds: int = 600  # 240 cut half of the first greedy eval's games short (2026-10-29: 120-240 s a game, 24 at once); an endless siege once held a whole eval for 900 s (no longer: vcmi's stalemate rule)
