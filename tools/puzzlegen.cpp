// Short-mate puzzle finder and bounded full-legal-move proof verifier.
//
// Legacy TSV mode (default): reads SFEN lines on stdin, writes one line per
// position with a forced mate of at most --max plies (royal capture included;
// tsume "1-te" = 3 plies, "3-te" = 5, "5-te" = 7):
//   SFEN \t length \t nodes \t legal \t solution moves (space separated)
// --contrast instead writes positions with at least one checking move and no
// such mate, with length 0 and the checking moves in the last field.
//
// Verified batch mode (--verify-tsv): reads tab-separated requests on stdin:
//   id \t mode \t max_len \t nodes \t complete_nodes \t root_sfen \t prefix_moves
// where mode is "attacker" or "defender", and writes one JSON object per line
// using exact dai::Game transitions and bounded proof search (src/proof.*).
//
// Both modes accept --promotion chu|honshogi and --counter-strike all|lishogi|jcsa.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "../src/game.h"
#include "../src/mate.h"
#include "../src/movegen.h"
#include "../src/notation.h"
#include "../src/proof.h"

using namespace dai;

namespace {

std::string jsonEsc(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 4);
  for (char c : s) {
    if (c == '"' || c == '\\') out += '\\';
    if (c == '\n') { out += "\\n"; continue; }
    if (c == '\r') { out += "\\r"; continue; }
    if (c == '\t') { out += "\\t"; continue; }
    out += c;
  }
  return out;
}

std::string moveArrayJson(const std::vector<Move>& moves) {
  std::string s = "[";
  for (size_t i = 0; i < moves.size(); ++i) {
    if (i) s += ',';
    s += '"';
    s += moveToUsi(moves[i]);
    s += '"';
  }
  s += ']';
  return s;
}

std::vector<std::string> splitTab(const std::string& line) {
  std::vector<std::string> out;
  size_t start = 0;
  while (true) {
    size_t pos = line.find('\t', start);
    if (pos == std::string::npos) {
      out.push_back(line.substr(start));
      break;
    }
    out.push_back(line.substr(start, pos - start));
    start = pos + 1;
  }
  return out;
}

int runVerifyTsv(int defaultMaxLen, uint64_t defaultNodes, uint64_t defaultCompleteNodes,
                 bool useSolverHints) {
  ProofVerifier verifier(32);
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty() || line[0] == '#') continue;
    auto fields = splitTab(line);
    if (fields.size() < 6) continue;
    const std::string& id = fields[0];
    const std::string& mode = fields[1];
    const int maxLen = fields[2].empty() ? defaultMaxLen : std::atoi(fields[2].c_str());
    const uint64_t nodes =
        fields[3].empty() ? defaultNodes : std::strtoull(fields[3].c_str(), nullptr, 10);
    const uint64_t compNodes =
        fields[4].empty() ? defaultCompleteNodes : std::strtoull(fields[4].c_str(), nullptr, 10);
    const std::string& rootSfen = fields[5];
    const std::string prefixStr = fields.size() >= 7 ? fields[6] : "";

    Position startPos;
    std::string err;
    if (!parseSfen(rootSfen == "startpos" ? kStartSfen : rootSfen, startPos, &err)) {
      std::cout << "{\"id\":\"" << jsonEsc(id) << "\",\"mode\":\"" << jsonEsc(mode)
                << "\",\"status\":\"invalid\",\"outcome\":null,\"reject_reason\":\"bad_sfen\"}\n";
      continue;
    }
    Game game(startPos);
    bool badPrefix = false;
    if (!prefixStr.empty()) {
      std::istringstream iss(prefixStr);
      std::string tok;
      while (iss >> tok) {
        Move m;
        if (!parseUsi(tok, m) || !game.play(m)) {
          badPrefix = true;
          break;
        }
      }
    }
    if (badPrefix) {
      std::cout << "{\"id\":\"" << jsonEsc(id) << "\",\"mode\":\"" << jsonEsc(mode)
                << "\",\"status\":\"invalid\",\"outcome\":null,\"reject_reason\":\"illegal_prefix_move\"}\n";
      continue;
    }

    const Position& cur = game.current();
    const std::string curSfen = toSfen(cur);
    const int stm = (cur.sideToMove == Sente) ? 0 : 1;
    const int ply = std::max(0, cur.moveNumber - 1);

    ProofConfig cfg;
    cfg.maxPlies = maxLen;
    cfg.nodeLimit = nodes;
    cfg.completeNodeLimit = compNodes;
    cfg.useSolverHints = useSolverHints;

    if (mode == "defender") {
      DefenderProofResult r = verifier.proveDefenderLoss(game, cfg);
      const char* outcome = (r.status == "proven_loss") ? "\"loss\"" : "null";
      const char* boundType =
          (r.status == "proven_loss") ? (r.exact ? "\"exact\"" : "\"upper_bound\"") : "null";
      std::cout << "{\"id\":\"" << jsonEsc(id)
                << "\",\"mode\":\"defender\""
                << ",\"status\":\"" << jsonEsc(r.status) << "\""
                << ",\"outcome\":" << outcome
                << ",\"plies\":" << r.plies
                << ",\"bound_type\":" << boundType
                << ",\"exact_shortest\":" << (r.exact ? "true" : "false")
                << ",\"solution_set_complete\":false"
                << ",\"solutions\":[]"
                << ",\"sample_pv\":" << moveArrayJson(r.samplePv)
                << ",\"checking_moves\":[]"
                << ",\"sfen\":\"" << jsonEsc(curSfen) << "\""
                << ",\"stm\":" << stm
                << ",\"ply\":" << ply
                << ",\"rep_count\":" << r.repCount
                << ",\"att_royals\":" << r.stmRoyals
                << ",\"def_royals\":" << r.oppRoyals
                << ",\"legal_count\":" << r.legalCount
                << ",\"nodes_used\":" << r.nodesUsed
                << ",\"reject_reason\":\"" << jsonEsc(r.rejectReason) << "\""
                << ",\"losing_child\":null}\n";
    } else {
      AttackerProofResult r = verifier.proveAttackerWin(game, cfg);
      const char* outcome = (r.status == "proven_win") ? "\"win\"" : "null";
      const char* boundType =
          (r.status == "proven_win")
              ? (r.exactShortest ? "\"exact\"" : "\"upper_bound\"")
              : "null";
      std::cout << "{\"id\":\"" << jsonEsc(id)
                << "\",\"mode\":\"attacker\""
                << ",\"status\":\"" << jsonEsc(r.status) << "\""
                << ",\"outcome\":" << outcome
                << ",\"plies\":" << r.plies
                << ",\"bound_type\":" << boundType
                << ",\"exact_shortest\":" << (r.exactShortest ? "true" : "false")
                << ",\"solution_set_complete\":" << (r.solutionSetComplete ? "true" : "false")
                << ",\"solutions\":" << moveArrayJson(r.solutions)
                << ",\"sample_pv\":" << moveArrayJson(r.samplePv)
                << ",\"checking_moves\":" << moveArrayJson(r.checkingMoves)
                << ",\"sfen\":\"" << jsonEsc(curSfen) << "\""
                << ",\"stm\":" << stm
                << ",\"ply\":" << ply
                << ",\"rep_count\":" << r.repCount
                << ",\"att_royals\":" << r.attRoyals
                << ",\"def_royals\":" << r.defRoyals
                << ",\"legal_count\":" << r.legalCount
                << ",\"nodes_used\":" << r.nodesUsed
                << ",\"disproved_up_to\":" << r.disprovedUpTo
                << ",\"solver_no_mate\":" << (r.solverNoMate ? "true" : "false")
                << ",\"used_solver_hint\":" << (r.usedSolverHint ? "true" : "false")
                << ",\"used_fallback\":" << (r.usedFallback ? "true" : "false")
                << ",\"reject_reason\":\"" << jsonEsc(r.rejectReason) << "\""
                << ",\"losing_child\":";
      if (r.losingChild.valid) {
        const auto& lc = r.losingChild;
        std::cout << "{\"move\":\"" << moveToUsi(lc.attackerMove)
                  << "\",\"sfen\":\"" << jsonEsc(lc.sfen)
                  << "\",\"plies\":" << lc.plies
                  << ",\"bound_type\":" << (lc.exact ? "\"exact\"" : "\"upper_bound\"")
                  << ",\"stm\":" << lc.stm
                  << ",\"rep_count\":" << lc.repCount
                  << ",\"att_royals\":" << lc.attRoyals
                  << ",\"def_royals\":" << lc.defRoyals
                  << ",\"legal_count\":" << lc.legalCount << "}";
      } else {
        std::cout << "null";
      }
      std::cout << "}\n";
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  int maxLen = 7;
  bool contrast = false;
  bool verifyTsv = false;
  bool useSolverHints = true;
  uint64_t nodes = 200000;
  uint64_t completeNodes = 100000;

  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--contrast")) {
      contrast = true;
    } else if (!std::strcmp(argv[i], "--verify-tsv")) {
      verifyTsv = true;
    } else if (!std::strcmp(argv[i], "--no-solver-hints")) {
      useSolverHints = false;
    } else if (!std::strcmp(argv[i], "--max") && i + 1 < argc) {
      maxLen = std::atoi(argv[++i]);
    } else if (!std::strcmp(argv[i], "--nodes") && i + 1 < argc) {
      nodes = std::strtoull(argv[++i], nullptr, 10);
    } else if (!std::strcmp(argv[i], "--complete-nodes") && i + 1 < argc) {
      completeNodes = std::strtoull(argv[++i], nullptr, 10);
    } else if (!std::strcmp(argv[i], "--promotion") && i + 1 < argc) {
      PromotionRule pr;
      if (!parsePromotionRule(argv[++i], pr)) {
        std::fprintf(stderr, "unknown promotion rule: %s\n", argv[i]);
        return 1;
      }
      setPromotionRule(pr);
    } else if (!std::strcmp(argv[i], "--counter-strike") && i + 1 < argc) {
      CounterStrike cs;
      if (!parseCounterStrike(argv[++i], cs)) {
        std::fprintf(stderr, "unknown counter-strike rule: %s\n", argv[i]);
        return 1;
      }
      setCounterStrike(cs);
    }
  }

  if (verifyTsv) {
    return runVerifyTsv(maxLen, nodes, completeNodes, useSolverHints);
  }

  MateSolver solver(64);
  std::string line;
  long seen = 0, found = 0, unknown = 0;
  while (std::getline(std::cin, line)) {
    if (line.empty() || line[0] == '#') continue;
    Position pos;
    if (!parseSfen(line, pos)) continue;
    ++seen;
    const Color us = pos.sideToMove, them = ~us;
    const auto legal = generateLegal(pos);
    // Length 1: an enemy royal hangs (a lone one, or the last of two).
    std::vector<Move> sol;
    int len = 0;
    uint64_t used = 0;
    bool exhausted = false;
    for (const Move& m : legal) {
      Position c = pos;
      c.apply(m);
      if (c.royals(them) == 0) sol.push_back(m);
    }
    if (!sol.empty()) len = 1;
    for (int L = 3; !len && L <= maxLen; L += 2) {
      solver.setMaxPly(L);
      MateAnswer a = solver.solve(pos, nodes, false);
      used += a.nodes;
      if (a.result == MateResult::kUnknown && a.nodes >= nodes) { ++unknown; exhausted = true; break; }
      if (a.result != MateResult::kMate) continue;
      len = L;
      for (const Move& m : legal) {
        Position c = pos;
        c.apply(m);
        if (!royalAttacked(c, them)) continue;  // attacker moves must check
        solver.setMaxPly(L - 1);
        MateAnswer s = solver.solveAndInternal(c, nodes);
        used += s.nodes;
        if (s.result == MateResult::kMate) sol.push_back(m);
      }
    }
    if (contrast) {
      if (len || exhausted) continue;
      std::vector<Move> checks;
      for (const Move& m : legal) {
        Position c = pos;
        c.apply(m);
        if (royalAttacked(c, them)) checks.push_back(m);
      }
      if (checks.empty()) continue;
      ++found;
      std::cout << line << "\t0\t" << used << '\t' << legal.size() << '\t';
      for (size_t i = 0; i < checks.size(); ++i) std::cout << (i ? " " : "") << moveToUsi(checks[i]);
      std::cout << '\n';
      continue;
    }
    if (!len) continue;
    ++found;
    std::cout << line << '\t' << len << '\t' << used << '\t' << legal.size() << '\t';
    for (size_t i = 0; i < sol.size(); ++i) std::cout << (i ? " " : "") << moveToUsi(sol[i]);
    std::cout << '\n';
  }
  std::fprintf(stderr, "positions %ld, mates %ld, budget exhausted %ld\n", seen, found, unknown);
}
