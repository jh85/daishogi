// Ported from ../chushogi (src/az/selfplay.cpp, commit d578c81).

#include "selfplay.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>
#include <cstdio>
#include <fstream>
#include <random>

#include "../game.h"
#include "../material.h"
#include "../notation.h"

namespace az {

namespace {

const char* kB64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

std::string base64(const std::vector<uint8_t>& data) {
  std::string out;
  for (size_t i = 0; i < data.size(); i += 3) {
    uint32_t v = data[i] << 16;
    if (i + 1 < data.size()) v |= data[i + 1] << 8;
    if (i + 2 < data.size()) v |= data[i + 2];
    out += kB64[(v >> 18) & 63];
    out += kB64[(v >> 12) & 63];
    out += i + 1 < data.size() ? kB64[(v >> 6) & 63] : '=';
    out += i + 2 < data.size() ? kB64[v & 63] : '=';
  }
  return out;
}

std::string jsonEscape(const std::string& s) {
  std::string out;
  for (char c : s) {
    if (c == '"' || c == '\\') out += '\\';
    out += c;
  }
  return out;
}

// "win sente royals" -> "royals", "draw repetition" -> "repetition".
std::string reasonOf(const dai::Status& st) {
  const std::string token = dai::statusToken(st);
  return token.substr(token.rfind(' ') + 1);
}

std::array<float, 3> softmaxWdl(const float wdl[3]) {
  const float mx = std::max(wdl[0], std::max(wdl[1], wdl[2]));
  const float e0 = std::exp(wdl[0] - mx), e1 = std::exp(wdl[1] - mx),
              e2 = std::exp(wdl[2] - mx);
  const float s = e0 + e1 + e2;
  return {{e0 / s, e1 / s, e2 / s}};
}

}  // namespace

void RandomEval::evaluate(int n, const float*, float* policyOut, float* wdlOut) {
  std::fill(policyOut, policyOut + size_t(n) * kPolicySize, 0.0f);
  for (int i = 0; i < n; ++i) {
    wdlOut[3 * i] = 1.f / 3;
    wdlOut[3 * i + 1] = 1.f / 3;
    wdlOut[3 * i + 2] = 1.f / 3;
  }
}

dai::Move selectSelfplayMove(const SearchResult& search, int samplingPlies, int ply,
                             std::mt19937_64& rng, float temperature) {
  if (search.immediateWin || search.provenMate) return search.bestMove;
  if (samplingPlies >= 0 && ply >= samplingPlies) return search.bestMove;
  std::uniform_real_distribution<float> uni(0.f, 1.f);
  const float pick = uni(rng);
  if (temperature != 1.f && !search.policy.empty()) {
    // visits^(1/T), scaled by the largest share so the powers cannot underflow.
    float top = 0.f;
    for (const auto& kv : search.policy) top = std::max(top, kv.second);
    std::vector<double> w;
    w.reserve(search.policy.size());
    double total = 0.0;
    for (const auto& kv : search.policy) {
      w.push_back(kv.second > 0.f ? std::pow(double(kv.second) / top, 1.0 / temperature) : 0.0);
      total += w.back();
    }
    double acc = 0.0;
    for (size_t i = 0; i < w.size(); ++i) {
      acc += w[i] / total;
      if (pick <= acc + 1e-9) return indexToMove(search.policy[i].first);
    }
    return search.bestMove;
  }
  float acc = 0.f;
  for (const auto& kv : search.policy) {
    acc += kv.second;
    if (pick <= acc + 1e-9f) return indexToMove(kv.first);
  }
  return search.bestMove;
}

float moveTemperature(const SelfplayConfig& cfg, int ply) {
  if (cfg.moveTempEarly == cfg.moveTempLate) return cfg.moveTempLate;
  return cfg.moveTempLate + (cfg.moveTempEarly - cfg.moveTempLate) *
                                std::pow(0.5f, static_cast<float>(ply) / cfg.moveTempHalflife);
}

GameRecord playGame(const std::string& initialSfen, const SelfplayConfig& cfg,
                    Evaluator& eval) {
  dai::Position start;
  if (!dai::parseSfen(initialSfen, start)) {
    std::fprintf(stderr, "error: bad initial SFEN\n");
    return {};
  }
  dai::Game game(start);
  return playGame(game, {}, cfg, eval, /*preservePly=*/false);
}

GameRecord playGame(const dai::Game& startGame, const std::vector<uint64_t>& priorHashes,
                    const SelfplayConfig& cfg, Evaluator& eval, bool preservePly) {
  std::mt19937_64 rng(cfg.seed);

  dai::Game game = startGame;
  std::vector<uint64_t> hashes = priorHashes;
  const int basePly =
      preservePly ? std::max(0, game.initial().moveNumber - 1) : 0;
  const int startPlies = basePly + static_cast<int>(game.plies());

  GameRecord rec;
  rec.initialSfen = dai::toSfen(game.current());
  rec.rootSfen = dai::toSfen(game.initial());
  for (const dai::Move& pm : game.moves()) rec.prefixMoves.push_back(dai::moveToUsi(pm));
  rec.startPly = startPlies;
  rec.startMode = cfg.startMode;
  rec.startEntry = cfg.startEntry;
  rec.startSource = cfg.startSource;
  rec.startDistance = cfg.startDistance;
  rec.samplingPlies = cfg.tempPlies;
  rec.moveTempEarly = cfg.moveTempEarly;
  rec.moveTempLate = cfg.moveTempLate;
  rec.moveTempHalflife = cfg.moveTempHalflife;
  rec.materialBlend = cfg.mcts.materialBlend;
  rec.materialScale = cfg.mcts.materialScale;
  rec.capturePrior = cfg.mcts.capturePrior;
  rec.rootPolicyTemperature = cfg.mcts.rootPolicyTemperature;
  rec.fullSearchProb = cfg.fullSearchProb;
  rec.fastSims = cfg.fastSims;
  rec.plyCap = cfg.mcts.maxPlyCap;
  rec.gamePlies = cfg.gamePlies;
  rec.mateNodes = cfg.mcts.rootMateNodes;
  rec.probeDepth = cfg.mcts.probeDepth;
  rec.probeNodes = cfg.mcts.probeNodes;
  rec.modelId = cfg.modelId;
  rec.gameId = cfg.gameId;

  MctsConfig mctsCfg = cfg.mcts;
  if (cfg.gamePlies > 0) {
    // Per-game ply budget counts from the start position and does not touch
    // the encoder's global plyCap(). Ensure MCTS does not falsely treat
    // positions past global maxPlyCap as immediate terminal draws.
    mctsCfg.maxPlyCap = std::max(mctsCfg.maxPlyCap, startPlies + cfg.gamePlies);
  }
  Mcts mcts(mctsCfg);
  MctsConfig fastCfg = mctsCfg;
  fastCfg.sims = std::max(1, cfg.fastSims);
  fastCfg.rootNoise = false;
  Mcts fast(fastCfg);
  std::uniform_real_distribution<float> coin(0.f, 1.f);
  std::vector<float> planes(kNumPlanes * kBoard);

  while (true) {
    const dai::Position& pos = game.current();
    const int played = static_cast<int>(rec.moves.size());
    const int plies = startPlies + played;
    rec.material.push_back(dai::materialBalance(pos));  // src/material.h
    // Adjudication: the game rules, then per-game ply budget or global ply cap.
    const dai::Status st = game.status();
    if (st.outcome != dai::Outcome::Ongoing) {
      rec.reason = reasonOf(st);
      rec.result = st.outcome == dai::Outcome::SenteWins  ? 1
                   : st.outcome == dai::Outcome::GoteWins ? -1
                                                          : 0;
      rec.truncated = false;
      break;
    }
    if (cfg.gamePlies > 0) {
      if (played >= cfg.gamePlies) {
        rec.reason = "game_plies";
        rec.result = 0;
        rec.truncated = true;
        break;
      }
    } else if (plies >= cfg.mcts.maxPlyCap) {
      rec.reason = "plycap";
      rec.result = 0;
      rec.truncated = true;
      break;
    }

    const bool flip = pos.sideToMove == dai::Gote;
    const dai::Position canon = flip ? pos.flipped() : pos;
    const uint64_t curKey = gameKey(pos);
    const int repCount =  // occurrences before the current position
        static_cast<int>(std::count(hashes.begin(), hashes.end(), curKey));
    // The coin is drawn only when randomization is on, so the default
    // keeps the chushogi RNG stream.
    const bool full = cfg.fullSearchProb >= 1.f || coin(rng) < cfg.fullSearchProb;
    SearchResult res = (full ? mcts : fast).search(canon, flip, hashes, plies, eval, rng);
    rec.rootMates += res.provenMate;
    rec.probes += res.probes;
    rec.probeMates += res.probeMates;
    rec.solverNodes += res.mateNodes;
    if (res.policy.empty()) {  // no legal moves (should be caught by status)
      rec.reason = "nomoves";
      rec.result = flip ? 1 : -1;
      rec.truncated = false;
      break;
    }

    // Record the sample (full searches only).
    if (full) {
      Sample smp;
      smp.ply = plies;
      smp.stm = pos.sideToMove;
      encodePlanes(canon, repCount, plies, planes.data());
      smp.packedPlanes.resize(kPackedBytes);
      smp.progress = packPlanes(planes.data(), smp.packedPlanes.data());
      smp.policy = res.policy;
      if (res.immediateWin || res.provenMate) {
        std::vector<float> dummyPolicy(kPolicySize);
        float rawWdl[3] = {0.f, 0.f, 0.f};
        std::vector<std::vector<int>> idx{{res.policy[0].first}};
        eval.evaluateLegal(1, planes.data(), idx, dummyPolicy.data(), rawWdl);
        smp.netWdl = softmaxWdl(rawWdl);
      } else {
        smp.netWdl = res.rootWdl;
      }
      smp.rootQ = res.rootQ;
      smp.a0gb = res.a0gb;
      rec.samples.push_back(std::move(smp));
    }

    // Choose the move: temperature sampling early, argmax later.
    const dai::Move chosen =
        selectSelfplayMove(res, cfg.tempPlies, played, rng, moveTemperature(cfg, played));
    const dai::Move real = flip ? dai::flipMove(chosen) : chosen;
    rec.moves.push_back(dai::moveToUsi(real));
    hashes.push_back(curKey);
    game.playUnchecked(real);
  }

  rec.finalSfen = dai::toSfen(game.current());

  // Fill z targets.
  for (Sample& s : rec.samples) {
    if (rec.result == 0)
      s.z = 0.5f;
    else
      s.z = (s.stm == 0 && rec.result == 1) || (s.stm == 1 && rec.result == -1) ? 1.0f
                                                                                : 0.0f;
  }
  return rec;
}

void writeGameRecord(const GameRecord& rec, const std::string& path) {
  std::ofstream f(path);
  f << "{\"selfplay\":{\"sampling_plies\":" << rec.samplingPlies
    << ",\"move_temperature\":{\"early\":" << rec.moveTempEarly
    << ",\"late\":" << rec.moveTempLate << ",\"halflife\":" << rec.moveTempHalflife << "}"
    << ",\"material_blend\":{\"lambda\":" << rec.materialBlend
    << ",\"scale\":" << rec.materialScale << "},\"capture_prior\":" << rec.capturePrior
    << ",\"root_policy_temperature\":" << rec.rootPolicyTemperature
    << ",\"full_search_prob\":" << rec.fullSearchProb << ",\"fast_sims\":" << rec.fastSims
    << ",\"ply_cap\":" << rec.plyCap << ",\"game_plies\":" << rec.gamePlies
    << ",\"mate_nodes\":" << rec.mateNodes << ",\"probe_depth\":" << rec.probeDepth
    << ",\"probe_nodes\":" << rec.probeNodes << ",\"counter_strike\":\""
    << dai::counterStrikeName(dai::counterStrike()) << "\",\"promotion\":\""
    << dai::promotionRuleName(dai::promotionRule()) << "\"},\n";
  if (!rec.modelId.empty()) f << " \"model_id\": \"" << jsonEscape(rec.modelId) << "\",\n";
  if (!rec.gameId.empty()) f << " \"game_id\": \"" << jsonEscape(rec.gameId) << "\",\n";
  f << " \"start_ply\": " << rec.startPly << ",\n";
  f << " \"start\": {\"mode\": \"" << jsonEscape(rec.startMode) << "\", \"entry\": ";
  if (rec.startEntry.empty()) f << "null";
  else f << "\"" << jsonEscape(rec.startEntry) << "\"";
  f << ", \"source\": \"" << jsonEscape(rec.startSource) << "\", \"distance\": ";
  if (rec.startDistance < 0) f << "null";
  else f << rec.startDistance;
  f << ", \"ply\": " << rec.startPly << ", \"game_plies\": " << rec.gamePlies;
  if (!rec.prefixMoves.empty()) {
    f << ", \"root_sfen\": \"" << jsonEscape(rec.rootSfen) << "\", \"prefix_moves\": [";
    for (size_t i = 0; i < rec.prefixMoves.size(); ++i)
      f << (i ? ", " : "") << "\"" << rec.prefixMoves[i] << "\"";
    f << "]";
  }
  f << "},\n";
  f << " \"mate_stats\": {\"root_mates\":" << rec.rootMates << ",\"probes\":" << rec.probes
    << ",\"probe_mates\":" << rec.probeMates << ",\"solver_nodes\":" << rec.solverNodes
    << "},\n";
  f << " \"initial\": \"" << jsonEscape(rec.initialSfen) << "\",\n";
  f << " \"final\": \"" << jsonEscape(rec.finalSfen) << "\",\n";
  f << " \"result\": " << rec.result << ", \"truncated\": " << (rec.truncated ? "true" : "false")
    << ", \"outcome\": ";
  if (rec.truncated) f << "null";
  else f << rec.result;
  f << ", \"reason\": \"" << jsonEscape(rec.reason)
    << "\",\n \"moves\": [";
  for (size_t i = 0; i < rec.moves.size(); ++i)
    f << (i ? ", " : "") << "\"" << rec.moves[i] << "\"";
  f << "],\n \"material\": [";
  for (size_t i = 0; i < rec.material.size(); ++i) f << (i ? ", " : "") << rec.material[i];
  f << "],\n \"samples\": [\n";
  for (size_t i = 0; i < rec.samples.size(); ++i) {
    const Sample& s = rec.samples[i];
    f << "  {\"ply\": " << s.ply << ", \"stm\": " << s.stm << ", \"policy\": [";
    for (size_t j = 0; j < s.policy.size(); ++j)
      f << (j ? ", " : "") << "[" << s.policy[j].first << ", " << s.policy[j].second
        << "]";
    f << "], \"net_wdl\": [" << s.netWdl[0] << ", " << s.netWdl[1] << ", " << s.netWdl[2]
      << "], \"rootq\": " << s.rootQ << ", \"a0gb\": " << s.a0gb << ", \"z\": " << s.z
      << ", \"progress\": " << s.progress << ", \"planes\": \""
      << base64(s.packedPlanes) << "\"}" << (i + 1 < rec.samples.size() ? ",\n" : "\n");
  }
  f << "]}\n";
}

}  // namespace az
