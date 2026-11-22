#include "StdInc.h"
#include "AlphaMapAI.h"

#include "lib/callback/CCallback.h"
#include "lib/mapObjects/CGHeroInstance.h"
#include "lib/mapObjects/CGTownInstance.h"
#include "lib/networkPacks/PacksForClientBattle.h"
#include "lib/networkPacks/PacksForServer.h"
#include "lib/networkPacks/SaveLocalState.h"

#include <cmath>

using namespace MapSchema;

// The recording of another player's decisions as ours (Nullkiller2's: Teacher.cpp, the AlphaTeacherAI library; a human
// player's: Recorder.cpp, the AlphaRecorderAI library): each request the player sends on its turn (requestSent: the
// game state is still as it was) is encoded as our turn decision there and matched to the legal entry of ours that does
// the same, recorded as a decision with the player's flag (RECORD_TEACHER, RECORD_HUMAN); what has no equal among our
// actions is counted by kind and sent with the player's summary ("teacher": records.py). Its answers to yes/no,
// selection and level-up questions are recorded too: each question encoded as it is asked, kept, and recorded with
// the option its QueryReply chose. A human's requests are written raw too (ALPHA_RECORD_RAW: rawRequest).

namespace
{
std::string environment(const char * name, const std::string & fallback = "")
{
	const char * value = std::getenv(name);
	return value ? value : fallback;
}
}

void AlphaMapAI::initTeacher(std::shared_ptr<Environment> environmentPtr, std::shared_ptr<CCallback> callback)
{
	cb = callback; // (Nullkiller2's own callback: its settings, waitTillRealize and the rest, are left as it set them)
	cbc = callback;
	env = environmentPtr;
	playerID = *cb->getPlayerID();
	teacher = true;
	recordSocket = environment("ALPHA_MAP_RECORD_SOCKET");
	recordsPerDecision = environment("ALPHA_MAP_RECORD_FORMAT", "1") == "2";
	gameKey = sessionKey(environment("ALPHA_MAP_GAME_KEY", "game"));
	dayCap = std::stoi(environment("ALPHA_MAP_DAYS", "0"));
	teacherKeep = std::max(0, std::stoi(environment("ALPHA_MAP_TEACHER_KEEP", "0")));
	keepShadow = teacherKeep > 0 && environment("ALPHA_MAP_TEACHER_SHADOW", "0") == "1";
	keepRng.seed(std::stoull(environment("ALPHA_MAP_TEACHER_SEED", "0")) * 1000003ULL + static_cast<uint64_t>(playerID.getNum()));
	teacherLight = teacherKeep > 0 && environment("ALPHA_MAP_TEACHER_LIGHT", "0") == "1";
	teacherPairs = teacherKeep > 0 && environment("ALPHA_MAP_TEACHER_PAIRS", "0") == "1";
	if(teacherPairs)
		logAi->info("AlphaMapAI %s: each kept TURN record with its next TURN record (ALPHA_MAP_TEACHER_PAIRS)", playerID.toString());
	logAi->info("AlphaMapAI %s: recording Nullkiller2 as the teacher, day cap %d, records kept a day %d%s%s", playerID.toString(), dayCap, teacherKeep, teacherLight ? ", matched on light encodes" : "", keepShadow ? " (shadow: every record too)" : "");
}

int AlphaMapAI::keepSlot(int today)
{
	if(teacherKeep <= 0)
		return -2;
	if(today != keepDay)
	{
		closeKeepDay();
		keepDay = today;
		keepSeen = 0;
		++keepDays;
	}
	++keepSeen;
	++keepSeenAll;
	if(keepSeen <= teacherKeep)
		return keepSeen - 1;
	const int j = std::uniform_int_distribution<int>(1, keepSeen)(keepRng);
	return j <= teacherKeep ? j - 1 : -1;
}

void AlphaMapAI::closeKeepDay()
{
	if(awaitingSlot >= 0) // (the day's last kept TURN record: its partner is the next day's first, straight to keptDone)
	{
		awaitingSlot = -1;
		awaitingCarried = true;
	}
	for(auto & partner : keptPartner) // (the slots' partners go with the day, in serial order)
		if(partner)
			keptToday.push_back(std::move(*partner));
	keptPartner.clear();
	if(keptToday.empty())
		return;
	std::sort(keptToday.begin(), keptToday.end(), [](const Record & a, const Record & b) { return a.serial < b.serial; });
	if(keepShadow)
	{
		std::string serials;
		for(const auto & r : keptToday)
			serials += (serials.empty() ? "" : ", ") + std::to_string(r.serial);
		keptSerials += (keptSerials.empty() ? "[" : ", [") + std::to_string(keepDay) + ", [" + serials + "]]";
	}
	keepKeptAll += static_cast<int64_t>(keptToday.size());
	for(auto & r : keptToday)
		keptDone.push_back(std::move(r));
	keptToday.clear();
}

void AlphaMapAI::keepTeacherRecord(Record && entry, const Inputs & inputs)
{
	keepTeacherWire(std::move(entry), [&inputs]() { return inputs.wire(); });
}

void AlphaMapAI::keepTeacherWire(Record && entry, const std::function<std::string()> & wire)
{
	const int slot = keepSlot(entry.day); // (a new day closes the last one first: its awaited partner then carried)
	const bool every = slot == -2 || keepShadow;
	const bool turn = entry.kind == static_cast<int>(DecisionKind::TURN);
	std::string encoded;
	bool have = false;
	auto inputs = [&]() -> const std::string & {
		if(!have)
		{
			encoded = wire();
			have = true;
		}
		return encoded;
	};
	if(teacherPairs && turn && (awaitingSlot >= 0 || awaitingCarried) && slot >= 0) // (the partner drawn itself: one copy, flagged; its slot replaced later, the pair is gone)
	{
		entry.flags |= RECORD_PARTNER;
		awaitingSlot = -1;
		awaitingCarried = false;
	}
	if(teacherPairs && turn && (awaitingSlot >= 0 || awaitingCarried)) // (this record is the partner a kept one awaits)
	{
		Record partner = entry;
		partner.inputs = inputs();
		partner.flags |= RECORD_PARTNER;
		if(awaitingCarried)
			keptDone.push_back(std::move(partner));
		else
		{
			if(keptPartner.size() <= static_cast<size_t>(awaitingSlot))
				keptPartner.resize(awaitingSlot + 1);
			keptPartner[awaitingSlot] = std::move(partner);
		}
		awaitingSlot = -1;
		awaitingCarried = false;
	}
	if(teacherPairs && slot >= 0) // (the slot's new record: its old partner dropped; a TURN record awaits its own)
	{
		if(keptPartner.size() <= static_cast<size_t>(slot))
			keptPartner.resize(slot + 1);
		keptPartner[slot].reset();
		if(awaitingSlot == slot)
			awaitingSlot = -1;
		if(turn)
			awaitingSlot = slot;
	}
	if(!every && slot < 0)
		return; // (not drawn: never copied, compressed or sent; with ALPHA_MAP_TEACHER_LIGHT never encoded in full)
	entry.inputs = inputs();
	if(slot >= 0)
	{
		Record kept;
		if(every)
			kept = entry; // (shadow: a copy for the draw, the record itself goes as before)
		else
			kept = std::move(entry);
		if(slot == static_cast<int>(keptToday.size()))
			keptToday.push_back(std::move(kept));
		else
			keptToday[slot] = std::move(kept);
	}
	if(every)
		records.push_back(std::move(entry));
}

void AlphaMapAI::teacherTurnStarts()
{
	const int today = cb->getDate(Date::DAY);
	if(today != day)
	{
		day = today;
		decisionsToday = 0;
		futile.clear();
	}
	activeHero = ObjectInstanceID();
	activeTarget = int3(-1, -1, -1);
	lastChoice = Choice();
	lastChanged = -1;
}

void AlphaMapAI::teacherBlockingDialog(const std::string & text, const std::vector<Component> & components, QueryID askID, int soundID, bool selection, bool cancel)
{
	if(!teacher || stopping || (!selection && !cancel)) // (a dialog that only closes: no question)
		return;
	try
	{
		auto decision = blockingQuestion(text, components, soundID, selection, cancel);
		std::scoped_lock lock(recordsMutex);
		teacherQuestions[askID] = std::move(decision);
	}
	catch(const std::exception & e)
	{
		logAi->error("AlphaMapAI %s: the teacher's question was not encoded: %s", playerID.toString(), e.what());
		++errors;
	}
}

void AlphaMapAI::teacherLevelUp(const CGHeroInstance * hero, const std::vector<SecondarySkill> & skills, QueryID queryID)
{
	if(!teacher || stopping || skills.empty() || !hero)
		return;
	try
	{
		auto decision = levelUpQuestion(hero, skills);
		std::scoped_lock lock(recordsMutex);
		teacherQuestions[queryID] = std::move(decision);
	}
	catch(const std::exception & e)
	{
		logAi->error("AlphaMapAI %s: the teacher's level up was not encoded: %s", playerID.toString(), e.what());
		++errors;
	}
}

void AlphaMapAI::observe(const CPackForServer * pack, bool byPlayer)
{
	if(!teacher || stopping || (dayCap > 0 && cb->getDate(Date::DAY) > dayCap))
		return;
	if(dynamic_cast<const MakeAction *>(pack))
	{
		rawRequest(pack, 0, nullptr, "a battle's action: the battle model's records have it", byPlayer);
		return;
	}
	// The client's own requests, no decision of the player's: a save (where a later session may go on from), a pause,
	// the GUI's local state (SaveLocalState: its hero and town lists' order, sent as they change), the interface ready
	if(dynamic_cast<const SaveGame *>(pack) || dynamic_cast<const GamePause *>(pack) || dynamic_cast<const SaveLocalState *>(pack) || dynamic_cast<const AdvInterfaceReady *>(pack))
	{
		rawRequest(pack, 0, nullptr, "the game's, not a decision");
		return;
	}
	if(const auto * reply = dynamic_cast<const QueryReply *>(pack))
	{
		// A question we encoded when it was asked: recorded with the option of ours its answer is; others (the turn's
		// own query, dialogs that only close) are no decision
		uint64_t serial = 0;
		Choice chosen;
		std::string why;
		{
			std::scoped_lock lock(recordsMutex);
			const auto found = teacherQuestions.find(reply->qid);
			if(found == teacherQuestions.end())
				why = "no question of ours";
			else
			{
				auto decision = std::move(found->second);
				teacherQuestions.erase(found);
				const int answer = reply->reply.value_or(0);
				const auto option = std::find(decision.answers.begin(), decision.answers.end(), answer);
				if(option == decision.answers.end())
				{
					why = "QueryReply (an answer not among our options)";
					++teacherUnmatched[why];
				}
				else
				{
					Record entry;
					entry.day = cb->getDate(Date::DAY);
					entry.kind = static_cast<int>(decision.kind);
					entry.decisionsToday = decisionsToday;
					entry.flags = observedFlag;
					entry.choice.index = static_cast<int>(option - decision.answers.begin());
					entry.serial = entry.choice.record = ++recordSerial;
					serial = entry.serial;
					chosen = entry.choice;
					keepTeacherRecord(std::move(entry), decision.inputs); // (every record, or the day's draw: ALPHA_MAP_TEACHER_KEEP)
					++teacherMatched;
				}
			}
		}
		rawRequest(pack, serial, serial ? &chosen : nullptr, why);
		return;
	}
	try
	{
		const bool light = teacherLight; // (step 2: matched on a light encode, the full one made only for a record kept)
		auto decision = encode(DecisionKind::TURN, {}, {}, light);
		Choice choice;
		bool exact = true;
		std::string unmatched; // the request's kind, when it has no equal
		matchRequest(decision, pack, choice, exact, unmatched);
		// Troops or an artifact between two armies a turn does not pair (two heroes met, a hero at a garrison: only a
		// town's garrison and its visitor are): the exchange's decision, as our AI's when they meet (AlphaMapAI::exchange)
		ObjectInstanceID first, second;
		if(const auto * p = dynamic_cast<const ArrangeStacks *>(pack); p && p->id1 != p->id2)
			std::tie(first, second) = std::tuple(p->id1, p->id2);
		else if(const auto * p = dynamic_cast<const BulkMoveArmy *>(pack))
			std::tie(first, second) = std::tuple(p->srcArmy, p->destArmy);
		else if(const auto * p = dynamic_cast<const ExchangeArtifacts *>(pack); p && p->src.artHolder != p->dst.artHolder)
			std::tie(first, second) = std::tuple(p->src.artHolder, p->dst.artHolder);
		if(choice.type < 0 && first != ObjectInstanceID() && cb->getObj(first, false) && cb->getObj(second, false))
		{
			auto exchange = encode(DecisionKind::EXCHANGE, first, second, light);
			Choice met;
			bool metExact = true;
			std::string why;
			if(matchRequest(exchange, pack, met, metExact, why))
				std::tie(decision, choice, exact) = std::tuple(std::move(exchange), met, metExact);
		}
		if(light && keepShadow) // (the shadow test of step 2: the same request matched on today's full encode, compared)
			compareLightMatch(pack, decision, choice, exact, unmatched, first, second);
		if(choice.type < 0)
		{
			const auto kind = unmatched.empty() ? std::string(typeid(*pack).name()) : unmatched;
			{
				std::scoped_lock lock(recordsMutex); // (the counts are read by sendRecords, on the client's thread)
				++teacherUnmatched[kind];
			}
			rawRequest(pack, 0, nullptr, kind);
			return;
		}
		Record entry;
		entry.day = cb->getDate(Date::DAY);
		entry.kind = static_cast<int>(decision.kind);
		entry.decisionsToday = decisionsToday;
		entry.flags = observedFlag;
		entry.choice = choice;
		uint64_t serial = 0;
		{
			std::scoped_lock lock(recordsMutex);
			entry.serial = choice.record = ++recordSerial;
			entry.choice.record = entry.serial;
			serial = entry.serial;
			if(light) // (the record's inputs from today's full encode of its decision, made only if it is kept)
			{
				const auto kind = decision.kind;
				keepTeacherWire(std::move(entry), [&]() { return kind == DecisionKind::EXCHANGE ? encode(kind, first, second).inputs.wire() : encode(kind).inputs.wire(); });
			}
			else
				keepTeacherRecord(std::move(entry), decision.inputs); // (every record, or the day's draw: ALPHA_MAP_TEACHER_KEEP)
			++teacherMatched;
			teacherApproximate += exact ? 0 : 1;
		}
		rawRequest(pack, serial, &choice, exact ? "" : "approximate: our nearest amount or area");
		if(decision.kind == DecisionKind::TURN) // (an exchange's moves are not our turn's: AlphaMapAI::exchange)
		{
			++decisionsToday;
			lastChoice = choice;
			lastChoice.index = decision.echoIndex(choice.type, choice.index);
			lastChanged = 1;
		}
		if(choice.type == static_cast<int>(ActionType::END))
			sendRecords(false);
	}
	catch(const std::exception & e)
	{
		logAi->error("AlphaMapAI %s: the teacher's request was not recorded: %s", playerID.toString(), e.what());
		rawRequest(pack, 0, nullptr, std::string("not encoded: ") + e.what());
		++errors;
	}
}

void AlphaMapAI::compareLightMatch(const CPackForServer * pack, const Decision & lightDecision, const Choice & choice, bool exact, const std::string & unmatched, ObjectInstanceID first, ObjectInstanceID second)
{
	// Today's path: the full encode, its match, the exchange's when the turn has none
	auto full = encode(DecisionKind::TURN);
	Choice fullChoice;
	bool fullExact = true;
	std::string fullUnmatched;
	matchRequest(full, pack, fullChoice, fullExact, fullUnmatched);
	if(fullChoice.type < 0 && first != ObjectInstanceID() && cb->getObj(first, false) && cb->getObj(second, false))
	{
		auto exchange = encode(DecisionKind::EXCHANGE, first, second);
		Choice met;
		bool metExact = true;
		std::string why;
		if(matchRequest(exchange, pack, met, metExact, why))
			std::tie(full, fullChoice, fullExact) = std::tuple(std::move(exchange), met, metExact);
	}
	const bool same = fullChoice.type == choice.type && fullChoice.index == choice.index && fullChoice.cell == choice.cell && fullExact == exact && full.kind == lightDecision.kind
		&& (choice.type >= 0 || fullUnmatched == unmatched) && (choice.type < 0 || full.echoIndex(choice.type, choice.index) == lightDecision.echoIndex(choice.type, choice.index));
	std::scoped_lock lock(recordsMutex);
	++lightChecked;
	if(!same && ++lightMismatch <= 5)
		logAi->error("AlphaMapAI %s: a light match differs from the full one: light (kind %d, type %d, index %d, cell %d, exact %d, %s) full (kind %d, type %d, index %d, cell %d, exact %d, %s)", playerID.toString(),
			static_cast<int>(lightDecision.kind), choice.type, choice.index, choice.cell, exact ? 1 : 0, unmatched, static_cast<int>(full.kind), fullChoice.type, fullChoice.index, fullChoice.cell, fullExact ? 1 : 0, fullUnmatched);
}

void AlphaMapAI::initHuman(std::shared_ptr<Environment> environmentPtr, std::shared_ptr<CCallback> callback)
{
	initTeacher(environmentPtr, callback);
	observedFlag = RECORD_HUMAN;
	recordSocket = environment("ALPHA_RECORD_HUMAN_SOCKET", recordSocket);
	dayCap = 0; // (a human plays on as long as they like)
	const auto rawPath = environment("ALPHA_RECORD_RAW");
	if(!rawPath.empty())
		raw = std::make_unique<std::ofstream>(rawPath, std::ios::app);
	logAi->info("AlphaMapAI %s: recording the human player: records to %s, raw requests to %s", playerID.toString(), recordSocket.empty() ? "nowhere" : recordSocket, rawPath.empty() ? "nowhere" : rawPath);
}

namespace
{
std::string escaped(const std::string & text)
{
	std::string out;
	for(const char c : text)
	{
		if(c == '"' || c == '\\')
			out += '\\';
		if(static_cast<unsigned char>(c) >= 0x20)
			out += c;
	}
	return out;
}

std::string tile(const int3 & t)
{
	return "[" + std::to_string(t.x) + ", " + std::to_string(t.y) + ", " + std::to_string(t.z) + "]";
}

template<typename T>
std::string numbers(const std::vector<T> & values, const std::function<int64_t(const T &)> & number)
{
	std::string out = "[";
	for(size_t i = 0; i < values.size(); ++i)
		out += (i ? ", " : "") + std::to_string(number(values[i]));
	return out + "]";
}

std::string location(const ArtifactLocation & l)
{
	return "{\"holder\": " + std::to_string(l.artHolder.getNum()) + ", \"slot\": " + std::to_string(l.slot.getNum()) + ", \"creature\": " + (l.creature ? std::to_string(l.creature->getNum()) : "null") + "}";
}

/// A request's fields as sent, JSON ("request": its kind, then its own fields): the raw record of what the player did
std::string described(const CPackForServer * pack)
{
	auto id = [](const auto & value) { return std::to_string(value.getNum()); };
	if(const auto * p = dynamic_cast<const MoveHero *>(pack))
		return "\"request\": \"MoveHero\", \"hero\": " + id(p->hid) + ", \"path\": [" + [&] { std::string out; for(size_t i = 0; i < p->path.size(); ++i) out += (i ? ", " : "") + tile(p->path[i]); return out; }() + "], \"transit\": " + (p->transit ? "true" : "false");
	if(const auto * p = dynamic_cast<const RecruitCreatures *>(pack))
		return "\"request\": \"RecruitCreatures\", \"from\": " + id(p->tid) + ", \"to\": " + id(p->dst) + ", \"creature\": " + id(p->crid) + ", \"amount\": " + std::to_string(p->amount) + ", \"level\": " + std::to_string(p->level);
	if(const auto * p = dynamic_cast<const RazeStructure *>(pack))
		return "\"request\": \"RazeStructure\", \"town\": " + id(p->tid) + ", \"building\": " + id(p->bid);
	if(const auto * p = dynamic_cast<const BuildStructure *>(pack))
		return "\"request\": \"BuildStructure\", \"town\": " + id(p->tid) + ", \"building\": " + id(p->bid);
	if(const auto * p = dynamic_cast<const TradeOnMarketplace *>(pack))
		return "\"request\": \"TradeOnMarketplace\", \"market\": " + id(p->marketId) + ", \"hero\": " + id(p->heroId) + ", \"mode\": " + std::to_string(static_cast<int>(p->mode))
			+ ", \"sell\": " + numbers<TradeItemSell>(p->r1, [](const TradeItemSell & v) { return v.getNum(); }) + ", \"buy\": " + numbers<TradeItemBuy>(p->r2, [](const TradeItemBuy & v) { return v.getNum(); })
			+ ", \"amounts\": " + numbers<ui32>(p->val, [](const ui32 & v) { return static_cast<int64_t>(v); });
	if(const auto * p = dynamic_cast<const BuyArtifact *>(pack))
		return "\"request\": \"BuyArtifact\", \"hero\": " + id(p->hid) + ", \"artifact\": " + id(p->aid);
	if(const auto * p = dynamic_cast<const ArrangeStacks *>(pack))
		return "\"request\": \"ArrangeStacks\", \"what\": " + std::to_string(p->what) + ", \"from\": [" + id(p->id1) + ", " + id(p->p1) + "], \"to\": [" + id(p->id2) + ", " + id(p->p2) + "], \"amount\": " + std::to_string(p->val);
	if(const auto * p = dynamic_cast<const BulkMoveArmy *>(pack))
		return "\"request\": \"BulkMoveArmy\", \"slot\": " + id(p->srcSlot) + ", \"from\": " + id(p->srcArmy) + ", \"to\": " + id(p->destArmy);
	if(const auto * p = dynamic_cast<const BulkSplitStack *>(pack))
		return "\"request\": \"BulkSplitStack\", \"slot\": " + id(p->src) + ", \"army\": " + id(p->srcOwner) + ", \"amount\": " + std::to_string(p->amount);
	if(const auto * p = dynamic_cast<const BulkMergeStacks *>(pack))
		return "\"request\": \"BulkMergeStacks\", \"slot\": " + id(p->src) + ", \"army\": " + id(p->srcOwner);
	if(const auto * p = dynamic_cast<const BulkSplitAndRebalanceStack *>(pack))
		return "\"request\": \"BulkSplitAndRebalanceStack\", \"slot\": " + id(p->src) + ", \"army\": " + id(p->srcOwner);
	if(const auto * p = dynamic_cast<const DisbandCreature *>(pack))
		return "\"request\": \"DisbandCreature\", \"slot\": " + id(p->pos) + ", \"army\": " + id(p->id);
	if(const auto * p = dynamic_cast<const UpgradeCreature *>(pack))
		return "\"request\": \"UpgradeCreature\", \"slot\": " + id(p->pos) + ", \"army\": " + id(p->id) + ", \"creature\": " + id(p->cid);
	if(const auto * p = dynamic_cast<const GarrisonHeroSwap *>(pack))
		return "\"request\": \"GarrisonHeroSwap\", \"town\": " + id(p->tid);
	if(const auto * p = dynamic_cast<const ExchangeArtifacts *>(pack))
		return "\"request\": \"ExchangeArtifacts\", \"from\": " + location(p->src) + ", \"to\": " + location(p->dst);
	if(const auto * p = dynamic_cast<const BulkExchangeArtifacts *>(pack))
		return "\"request\": \"BulkExchangeArtifacts\", \"from\": " + id(p->srcHero) + ", \"to\": " + id(p->dstHero) + ", \"swap\": " + (p->swap ? "true" : "false") + ", \"equipped\": " + (p->equipped ? "true" : "false") + ", \"backpack\": " + (p->backpack ? "true" : "false");
	if(const auto * p = dynamic_cast<const HireHero *>(pack))
		return "\"request\": \"HireHero\", \"hero\": " + id(p->hid) + ", \"next\": " + id(p->nhid) + ", \"town\": " + id(p->tid);
	if(const auto * p = dynamic_cast<const DismissHero *>(pack))
		return "\"request\": \"DismissHero\", \"hero\": " + id(p->hid);
	if(const auto * p = dynamic_cast<const CastAdvSpell *>(pack))
		return "\"request\": \"CastAdvSpell\", \"hero\": " + id(p->hid) + ", \"spell\": " + id(p->sid) + ", \"tile\": " + tile(p->pos);
	if(const auto * p = dynamic_cast<const CastleTeleportHero *>(pack))
		return "\"request\": \"CastleTeleportHero\", \"hero\": " + id(p->hid) + ", \"to\": " + id(p->dest) + ", \"source\": " + std::to_string(p->source);
	if(const auto * p = dynamic_cast<const VisitTownBuilding *>(pack))
		return "\"request\": \"VisitTownBuilding\", \"town\": " + id(p->tid) + ", \"building\": " + id(p->bid);
	if(const auto * p = dynamic_cast<const BuildBoat *>(pack))
		return "\"request\": \"BuildBoat\", \"shipyard\": " + id(p->objid);
	if(const auto * p = dynamic_cast<const DigWithHero *>(pack))
		return "\"request\": \"DigWithHero\", \"hero\": " + id(p->id);
	if(const auto * p = dynamic_cast<const SetFormation *>(pack))
		return "\"request\": \"SetFormation\", \"hero\": " + id(p->hid);
	if(dynamic_cast<const EndTurn *>(pack))
		return "\"request\": \"EndTurn\"";
	if(const auto * p = dynamic_cast<const SaveGame *>(pack))
		return "\"request\": \"SaveGame\", \"file\": \"" + escaped(p->fname) + "\"";
	if(const auto * p = dynamic_cast<const QueryReply *>(pack))
		return "\"request\": \"QueryReply\", \"query\": " + id(p->qid) + ", \"reply\": " + (p->reply ? std::to_string(*p->reply) : "null");
	if(const auto * p = dynamic_cast<const MakeAction *>(pack))
		return "\"request\": \"MakeAction\", \"battle\": " + id(p->battleID) + ", \"action\": \"" + escaped(p->ba.toString()) + "\"";
	return "\"request\": \"" + escaped(typeid(*pack).name()) + "\"";
}
}

void AlphaMapAI::rawRequest(const CPackForServer * pack, uint64_t serial, const Choice * choice, const std::string & unmatched, bool byPlayer)
{
	if(!raw)
		return;
	std::string line = "{\"serial\": " + std::to_string(serial) + ", \"day\": " + std::to_string(cb->getDate(Date::DAY)) + ", \"player\": \"" + playerID.toString() + "\", \"actor\": \"" + (observedFlag != RECORD_HUMAN ? "nk2" : byPlayer ? "human" : "auto") + "\", " + described(pack)
		+ ", \"ours\": " + (choice ? "{\"type\": " + std::to_string(choice->type) + ", \"index\": " + std::to_string(choice->index) + ", \"cell\": " + std::to_string(choice->cell) + "}" : "null")
		+ ", \"note\": " + (unmatched.empty() ? "null" : "\"" + escaped(unmatched) + "\"") + "}\n";
	std::scoped_lock lock(rawMutex);
	*raw << line;
	raw->flush(); // (a game the player closes keeps every line)
}
