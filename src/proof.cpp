#include "proof.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <unordered_map>

#include "movegen.h"
#include "notation.h"

namespace dai {

namespace {

inline bool isLionPowerKind(Kind k) {
  return k == Lion || k == LionO || k == HornedFalcon || k == SoaringEagle;
}

// Conservative (never false-negative) O(1) check: could `att` possibly capture
// ALL of `def`'s royals in a single legal move?
bool mayCaptureAllRoyalsIn1(const Position& pos, Color def) {
  const Color att = ~def;
  int royals[4];
  int nRoyals = 0;
  for (int s = 0; s < kSquares; ++s) {
    const Piece p = pos.board[s];
    if (p && colorOf(p) == def && info(kindOf(p)).royal) {
      if (nRoyals < 4) royals[nRoyals] = s;
      ++nRoyals;
    }
  }
  if (nRoyals == 0) return true;
  if (nRoyals > 2) return false;
  if (nRoyals == 1) {
    const int r = royals[0];
    if (attackedBy(pos, att, r, kNoSquare)) return true;
    const int rx = sqX(r), ry = sqY(r);
    for (int dy = -2; dy <= 2; ++dy) {
      const int y = ry + dy;
      if (y < 0 || y >= kRanks) continue;
      for (int dx = -2; dx <= 2; ++dx) {
        const int x = rx + dx;
        if (x < 0 || x >= kFiles) continue;
        const Piece p = pos.board[makeSq(x, y)];
        if (p && colorOf(p) == att && isLionPowerKind(kindOf(p))) return true;
      }
    }
    return false;
  }
  // nRoyals == 2: only possible via a two-step lion-power double capture
  // (mid == r0 and to == r1, or vice versa), which requires dist(r0, r1) == 1
  // and an attacker lion-power piece adjacent to at least one of them.
  if (dist(royals[0], royals[1]) > 1) return false;
  for (int idx = 0; idx < 2; ++idx) {
    const int r = royals[idx];
    const int rx = sqX(r), ry = sqY(r);
    for (int dy = -1; dy <= 1; ++dy) {
      const int y = ry + dy;
      if (y < 0 || y >= kRanks) continue;
      for (int dx = -1; dx <= 1; ++dx) {
        if (dx == 0 && dy == 0) continue;
        const int x = rx + dx;
        if (x < 0 || x >= kFiles) continue;
        const Piece p = pos.board[makeSq(x, y)];
        if (p && colorOf(p) == att && isLionPowerKind(kindOf(p))) return true;
      }
    }
  }
  return false;
}

// Sound sufficient condition that NO single legal move by `~def` can leave `def`
// with zero legal moves: `def` has at least 3 pairwise-disjoint (from, empty_to)
// 1-step legal move pairs. A single attacker move alters at most m.mid and m.to
// (m.from holds an attacker piece), so at least one of the 3 pairs survives.
bool defenderGuaranteedLegalReply(const Position& pos, Color def) {
  std::array<bool, kSquares> used{};
  int pairs = 0;
  for (int s = 0; s < kSquares; ++s) {
    if (used[s]) continue;
    const Piece p = pos.board[s];
    if (!p || colorOf(p) != def) continue;
    const KindInfo& ki = info(kindOf(p));
    const int x = sqX(s), y = sqY(s);
    int foundTo = kNoSquare;
    for (Dir d : ki.steps) {
      const Dir u = physical(d, def);
      // Skip jumps (only 1-step moves cannot be blocked, though empty jump
      // targets also cannot be blocked! Checking |dx|<=2, |dy|<=2 is fine too
      // because jumps ignore intermediate squares).
      const int nx = x + u.dx, ny = y + u.dy;
      if (nx < 0 || nx >= kFiles || ny < 0 || ny >= kRanks) continue;
      const int t = makeSq(nx, ny);
      if (!used[t] && pos.board[t] == 0) {
        foundTo = t;
        break;
      }
    }
    if (foundTo == kNoSquare) {
      for (const Ray& r : ki.rays) {
        const Dir u = physical(Dir{r.dx, r.dy}, def);
        const int nx = x + u.dx, ny = y + u.dy;
        if (nx < 0 || nx >= kFiles || ny < 0 || ny >= kRanks) continue;
        const int t = makeSq(nx, ny);
        if (!used[t] && pos.board[t] == 0) {
          foundTo = t;
          break;
        }
      }
    }
    if (foundTo != kNoSquare) {
      used[s] = true;
      used[foundTo] = true;
      if (++pairs >= 3) return true;
    }
  }
  return false;
}

// Lightweight mutable mirror of dai::Game with push/pop for fast zero-copy search.
class ProofState {
 public:
  explicit ProofState(const Game& game) {
    const size_t n = game.plies() + 1;
    history_.reserve(n + 16);
    keys_.reserve(n + 16);
    checked_.reserve(n + 16);
    for (size_t i = 0; i < n; ++i) {
      const Position& p = game.at(i);
      history_.push_back(p);
      keys_.push_back(p.key());
      checked_.push_back(royalAttacked(p, p.sideToMove));
    }
    maxPriorCount_ = 1;
    for (size_t i = 0; i < n; ++i) {
      int c = 0;
      for (size_t j = 0; j <= i; ++j)
        if (keys_[j] == keys_[i] && history_[j].sameState(history_[i])) ++c;
      if (c > maxPriorCount_) maxPriorCount_ = c;
    }
  }

  const Position& current() const { return history_.back(); }
  uint64_t currentKey() const { return keys_.back(); }
  size_t historySize() const { return history_.size(); }
  int maxPriorCount() const { return maxPriorCount_; }

  int currentRepCount() const {
    const uint64_t k = keys_.back();
    const Position& p = history_.back();
    int count = 0;
    for (size_t i = 0; i + 1 < history_.size(); ++i)
      if (keys_[i] == k && history_[i].sameState(p)) ++count;
    return count;
  }

  void push(const Move& m) {
    Position next = history_.back();
    next.apply(m);
    keys_.push_back(next.key());
    checked_.push_back(royalAttacked(next, next.sideToMove));
    history_.push_back(next);
  }

  void pop() {
    history_.pop_back();
    keys_.pop_back();
    checked_.pop_back();
  }

  // Exact match to Game::positionStatus() in src/game.cpp.
  Status positionStatus() const {
    const Position& p = history_.back();
    if (p.royals(Sente) == 0) return {Outcome::GoteWins, EndReason::RoyalsCaptured};
    if (p.royals(Gote) == 0) return {Outcome::SenteWins, EndReason::RoyalsCaptured};

    // Fast path: cannot reach 4 occurrences with < 4 total positions (actually < 7
    // if no prior repeats, but < 4 is always impossible).
    const size_t last = history_.size() - 1;
    if (last < 3) return {};

    const uint64_t k = keys_.back();
    size_t first = last, count = 0;
    for (size_t i = 0; i <= last; ++i) {
      if (keys_[i] == k && history_[i].sameState(p)) {
        if (count++ == 0) first = i;
      }
    }
    if (count < 4) return {};

    for (Color victim : {p.sideToMove, ~p.sideToMove}) {
      bool all = true;
      for (size_t i = first + 1; i <= last && all; ++i)
        if (history_[i].sideToMove == victim && !checked_[i]) all = false;
      if (all)
        return {victim == Sente ? Outcome::SenteWins : Outcome::GoteWins,
                EndReason::PerpetualCheck};
    }
    return {Outcome::Draw, EndReason::Repetition};
  }

  Status status() const {
    Status s = positionStatus();
    if (s.outcome != Outcome::Ongoing) return s;
    if (generateLegal(current()).empty())
      return {current().sideToMove == Sente ? Outcome::GoteWins : Outcome::SenteWins,
              EndReason::NoLegalMoves};
    return s;
  }

 private:
  std::vector<Position> history_;
  std::vector<uint64_t> keys_;
  std::vector<bool> checked_;
  int maxPriorCount_ = 1;
};

struct SearchOut {
  ProofVerdict verdict = ProofVerdict::kDisproved;
  int plies = 0;  // Actual plies to termination when kProved
  std::vector<Move> pv;
};

struct ProofTTKey {
  uint64_t hash;
  uint8_t depth;
  uint8_t isAttacker;
  bool operator==(const ProofTTKey& o) const {
    return hash == o.hash && depth == o.depth && isAttacker == o.isAttacker;
  }
};

struct ProofTTKeyHash {
  size_t operator()(const ProofTTKey& k) const {
    return static_cast<size_t>(k.hash ^ (uint64_t(k.depth) << 56) ^
                               (uint64_t(k.isAttacker) << 55));
  }
};

struct ProofTTVal {
  ProofVerdict verdict;
  int plies;
  Move bestMove{};
  bool hasBest = false;
};

class BoundedSearch {
 public:
  BoundedSearch(Color attacker, uint64_t nodeLimit, MateSolver* solver,
                bool useSolverHints, size_t solverHintNodes)
      : attacker_(attacker),
        defender_(~attacker),
        attWin_(attacker == Sente ? Outcome::SenteWins : Outcome::GoteWins),
        defWin_(attacker == Sente ? Outcome::GoteWins : Outcome::SenteWins),
        nodeLimit_(nodeLimit),
        solver_(solver),
        useSolverHints_(useSolverHints),
        solverHintNodes_(solverHintNodes) {}

  uint64_t nodesUsed() const { return nodes_; }
  bool usedSolverHint() const { return usedSolverHint_; }
  bool sawFallbackCondition() const { return sawFallback_; }

  void setNodeLimit(uint64_t limit) { nodeLimit_ = limit; }
  void clearTT() { tt_.clear(); }

  // Fast 1-ply attacker win test (from an attacker-to-move Ongoing state).
  // Returns true + winning move if attacker can force immediate game-over win
  // in 1 ply (royal capture, NoLegalMoves, or PerpetualCheck).
  bool findWinIn1(ProofState& st, Move* winMove = nullptr) {
    if (nodes_ >= nodeLimit_) return false;
    const Position& pos = st.current();
    const bool mayCap = mayCaptureAllRoyalsIn1(pos, defender_);
    const bool mayRep = st.historySize() >= 6 || st.maxPriorCount() >= 2;
    const bool mayStale = !defenderGuaranteedLegalReply(pos, defender_);
    if (!mayCap && !mayRep && !mayStale) return false;

    ++nodes_;
    const std::vector<Move> legal = generateLegal(pos);
    if (mayCap) {
      for (const Move& m : legal) {
        if (capturesLastRoyal(pos, m)) {
          if (winMove) *winMove = m;
          return true;
        }
      }
    }
    if (!mayRep && !mayStale) return false;
    for (const Move& m : legal) {
      st.push(m);
      Status s = st.positionStatus();
      if (s.outcome == Outcome::Ongoing && mayStale) {
        if (generateLegal(st.current()).empty())
          s = {attWin_, EndReason::NoLegalMoves};
      }
      st.pop();
      if (s.outcome == attWin_) {
        if (winMove) *winMove = m;
        return true;
      }
    }
    return false;
  }

  // Attacker (OR) node: can attacker force a win in <= d plies?
  SearchOut proveAttacker(ProofState& st, int d) {
    if (nodes_ >= nodeLimit_) return {ProofVerdict::kUnknown, 0, {}};
    const Status ps = st.positionStatus();
    if (ps.outcome == attWin_) return {ProofVerdict::kProved, 0, {}};
    if (ps.outcome != Outcome::Ongoing) return {ProofVerdict::kDisproved, 0, {}};
    if (d <= 0) return {ProofVerdict::kDisproved, 0, {}};

    const bool canTT = (st.maxPriorCount() <= 1 && d <= 5 && st.historySize() + d < 7);
    ProofTTKey ttKey{st.currentKey(), static_cast<uint8_t>(d), 1};
    if (canTT) {
      auto it = tt_.find(ttKey);
      if (it != tt_.end()) {
        if (it->second.verdict == ProofVerdict::kDisproved)
          return {ProofVerdict::kDisproved, 0, {}};
        // Only short-circuit Proved if we can cheaply reconstruct PV or don't need full check;
        // if bestMove is recorded, verify & reconstruct only when needed, or return directly.
      }
    }

    // Immediate 1-ply win check
    Move m1{};
    if (findWinIn1(st, &m1)) {
      if (nodes_ > nodeLimit_) return {ProofVerdict::kUnknown, 0, {}};
      return {ProofVerdict::kProved, 1, {m1}};
    }
    if (nodes_ >= nodeLimit_) return {ProofVerdict::kUnknown, 0, {}};
    if (d == 1) {
      if (canTT) tt_[ttKey] = {ProofVerdict::kDisproved, 0, {}, false};
      return {ProofVerdict::kDisproved, 0, {}};
    }

    ++nodes_;
    const Position& pos = st.current();
    const std::vector<Move> legal = generateLegal(pos);
    if (legal.empty()) {
      // Side to move (attacker) has no legal moves -> attacker loses.
      return {ProofVerdict::kDisproved, 0, {}};
    }
    if (pos.royals(defender_) != 1) sawFallback_ = true;

    // Move ordering: optional MateSolver hint (only when d >= 5 and single royal),
    // then checking moves, then captures/promotions, then quiet moves.
    Move hintMove{};
    bool hasHint = false;
    if (useSolverHints_ && solver_ && d >= 5 && pos.royals(defender_) == 1 &&
        nodes_ < nodeLimit_) {
      solver_->setMaxPly(d);
      const size_t budget = std::min<size_t>(
          std::min<size_t>(solverHintNodes_, 2000),
          static_cast<size_t>(std::max<uint64_t>(200, (nodeLimit_ - nodes_) / 4)));
      MateAnswer ans = solver_->solve(pos, budget, true);
      if (ans.result == MateResult::kMate && !ans.pv.empty()) {
        hintMove = ans.pv[0];
        hasHint = true;
        usedSolverHint_ = true;
      }
    }

    CheckFilter cf(pos);
    std::vector<std::pair<int, Move>> ordered;
    ordered.reserve(legal.size());
    for (const Move& m : legal) {
      int score = 0;
      if (hasHint && m == hintMove) {
        score = 10000;
      } else {
        Position after = pos;
        after.apply(m);
        if (cf.givesCheck(m, after)) score += 1000;
        if (pos.board[m.to] != 0 || (m.mid != kNoSquare && pos.board[m.mid] != 0)) score += 100;
        if (m.promote) score += 50;
      }
      ordered.push_back({score, m});
    }
    std::stable_sort(ordered.begin(), ordered.end(),
                     [](const auto& a, const auto& b) { return a.first > b.first; });

    bool sawUnknown = false;
    for (const auto& kv : ordered) {
      if (nodes_ >= nodeLimit_) return {ProofVerdict::kUnknown, 0, {}};
      const Move& m = kv.second;
      st.push(m);
      SearchOut sub = proveDefender(st, d - 1);
      st.pop();
      if (sub.verdict == ProofVerdict::kProved) {
        if (kv.first < 1000) sawFallback_ = true;  // Non-checking winning move!
        std::vector<Move> pv;
        pv.reserve(1 + sub.pv.size());
        pv.push_back(m);
        pv.insert(pv.end(), sub.pv.begin(), sub.pv.end());
        if (canTT) tt_[ttKey] = {ProofVerdict::kProved, 1 + sub.plies, m, true};
        return {ProofVerdict::kProved, 1 + sub.plies, std::move(pv)};
      }
      if (sub.verdict == ProofVerdict::kUnknown) sawUnknown = true;
    }

    if (sawUnknown) return {ProofVerdict::kUnknown, 0, {}};
    if (canTT) tt_[ttKey] = {ProofVerdict::kDisproved, 0, {}, false};
    return {ProofVerdict::kDisproved, 0, {}};
  }

  // Defender (AND) node: does EVERY legal defender reply lose within <= d plies?
  SearchOut proveDefender(ProofState& st, int d) {
    if (nodes_ >= nodeLimit_) return {ProofVerdict::kUnknown, 0, {}};
    const Status ps = st.positionStatus();
    if (ps.outcome == attWin_) return {ProofVerdict::kProved, 0, {}};
    if (ps.outcome != Outcome::Ongoing) return {ProofVerdict::kDisproved, 0, {}};
    if (d <= 0) return {ProofVerdict::kDisproved, 0, {}};

    const bool canTT = (st.maxPriorCount() <= 1 && d <= 5 && st.historySize() + d < 7);
    ProofTTKey ttKey{st.currentKey(), static_cast<uint8_t>(d), 0};
    if (canTT) {
      auto it = tt_.find(ttKey);
      if (it != tt_.end() && it->second.verdict == ProofVerdict::kDisproved)
        return {ProofVerdict::kDisproved, 0, {}};
    }

    ++nodes_;
    const Position& pos = st.current();
    const std::vector<Move> legal = generateLegal(pos);
    if (legal.empty()) {
      // Defender has no legal moves -> attacker wins immediately (0 more plies).
      return {ProofVerdict::kProved, 0, {}};
    }

    // Pass 1: immediate counter-win check! If defender can capture all attacker
    // royals on the spot, attacker's line fails immediately.
    if (mayCaptureAllRoyalsIn1(pos, attacker_)) {
      for (const Move& m : legal) {
        if (capturesLastRoyal(pos, m)) {
          if (canTT) tt_[ttKey] = {ProofVerdict::kDisproved, 0, {}, false};
          return {ProofVerdict::kDisproved, 0, {}};
        }
      }
    }

    const int defRoyalsBefore = pos.royals(defender_);
    if (defRoyalsBefore != 1) sawFallback_ = true;

    // Pass 2: check every legal defender reply for terminal outcome or 1-ply
    // attacker win (handles non-evasion moves rapidly). Any reply surviving
    // 1-ply attacker capture is collected into `evasions`.
    // Fast sound refutation: at d >= 3, test the first safe-looking reply
    // (royal not attacked) immediately; if it disproves attacker, we return
    // kDisproved without scanning the remaining ~100 replies. If it loses,
    // we continue checking ALL remaining replies (100% exact AND-node soundness).
    struct Evasion {
      int priority;
      Move m;
    };
    std::vector<Evasion> evasions;
    int maxPlies = 0;
    std::vector<Move> worstPv;
    bool sawUnknown = false;
    bool triedEarlyRefute = false;

    for (const Move& m : legal) {
      if (nodes_ >= nodeLimit_) return {ProofVerdict::kUnknown, 0, {}};
      st.push(m);
      const Status cs = st.positionStatus();
      if (cs.outcome == attWin_) {
        // Defender lost immediately (e.g. perpetual check).
        if (1 > maxPlies || worstPv.empty()) {
          maxPlies = std::max(maxPlies, 1);
          worstPv = {m};
        }
        st.pop();
        continue;
      }
      if (cs.outcome != Outcome::Ongoing) {
        // Defender counter-won or reached repetition draw!
        st.pop();
        if (canTT) tt_[ttKey] = {ProofVerdict::kDisproved, 0, {}, false};
        return {ProofVerdict::kDisproved, 0, {}};
      }
      if (d == 1) {
        // Defender survived the ply and attacker has 0 plies left.
        st.pop();
        if (canTT) tt_[ttKey] = {ProofVerdict::kDisproved, 0, {}, false};
        return {ProofVerdict::kDisproved, 0, {}};
      }

      if (st.current().royals(defender_) != defRoyalsBefore) {
        sawFallback_ = true;  // e.g., Drunk Elephant promoted to Prince!
      }

      // Fast check: does attacker have an immediate 1-ply win after `m`?
      Move attWin1{};
      if (findWinIn1(st, &attWin1)) {
        if (nodes_ > nodeLimit_) {
          st.pop();
          return {ProofVerdict::kUnknown, 0, {}};
        }
        if (2 > maxPlies || worstPv.empty()) {
          maxPlies = std::max(maxPlies, 2);
          worstPv = {m, attWin1};
        }
        st.pop();
        continue;
      }
      if (nodes_ >= nodeLimit_) {
        st.pop();
        return {ProofVerdict::kUnknown, 0, {}};
      }

      if (d == 2) {
        // Attacker had only 1 ply left after `m` and has no 1-ply win!
        st.pop();
        if (canTT) tt_[ttKey] = {ProofVerdict::kDisproved, 0, {}, false};
        return {ProofVerdict::kDisproved, 0, {}};
      }

      const bool notChecked = !royalAttacked(st.current(), defender_);
      if (!triedEarlyRefute && notChecked) {
        triedEarlyRefute = true;
        SearchOut sub = proveAttacker(st, d - 1);
        st.pop();
        if (sub.verdict == ProofVerdict::kDisproved) {
          if (canTT) tt_[ttKey] = {ProofVerdict::kDisproved, 0, {}, false};
          return {ProofVerdict::kDisproved, 0, {}};
        }
        if (sub.verdict == ProofVerdict::kUnknown) {
          sawUnknown = true;
        } else if (1 + sub.plies > maxPlies || worstPv.empty()) {
          maxPlies = 1 + sub.plies;
          worstPv.clear();
          worstPv.reserve(1 + sub.pv.size());
          worstPv.push_back(m);
          worstPv.insert(worstPv.end(), sub.pv.begin(), sub.pv.end());
        }
        continue;
      }

      // Compute refutation priority for d >= 3: Prince promotions, captures,
      // royal moves, and non-checked replies are tried first to disprove fast.
      int prio = 0;
      if (st.current().royals(defender_) > defRoyalsBefore) prio += 10000;
      if (pos.board[m.to] != 0) prio += 500;
      if (info(kindOf(pos.board[m.from])).royal) prio += 200;
      if (notChecked) prio += 100;
      evasions.push_back({prio, m});
      st.pop();
    }

    if (evasions.empty()) {
      if (sawUnknown) return {ProofVerdict::kUnknown, 0, {}};
      if (canTT) tt_[ttKey] = {ProofVerdict::kProved, maxPlies, {}, false};
      return {ProofVerdict::kProved, maxPlies, std::move(worstPv)};
    }

    std::stable_sort(evasions.begin(), evasions.end(),
                     [](const Evasion& a, const Evasion& b) { return a.priority > b.priority; });

    for (const Evasion& ev : evasions) {
      if (nodes_ >= nodeLimit_) return {ProofVerdict::kUnknown, 0, {}};
      st.push(ev.m);
      SearchOut sub = proveAttacker(st, d - 1);
      st.pop();
      if (sub.verdict == ProofVerdict::kDisproved) {
        if (canTT) tt_[ttKey] = {ProofVerdict::kDisproved, 0, {}, false};
        return {ProofVerdict::kDisproved, 0, {}};
      }
      if (sub.verdict == ProofVerdict::kUnknown) {
        sawUnknown = true;
        continue;
      }
      if (1 + sub.plies > maxPlies || worstPv.empty()) {
        maxPlies = 1 + sub.plies;
        worstPv.clear();
        worstPv.reserve(1 + sub.pv.size());
        worstPv.push_back(ev.m);
        worstPv.insert(worstPv.end(), sub.pv.begin(), sub.pv.end());
      }
    }

    if (sawUnknown) return {ProofVerdict::kUnknown, 0, {}};
    if (canTT) tt_[ttKey] = {ProofVerdict::kProved, maxPlies, {}, false};
    return {ProofVerdict::kProved, maxPlies, std::move(worstPv)};
  }

 private:
  Color attacker_;
  Color defender_;
  Outcome attWin_;
  Outcome defWin_;
  uint64_t nodeLimit_;
  uint64_t nodes_ = 0;
  MateSolver* solver_;
  bool useSolverHints_;
  size_t solverHintNodes_;
  bool usedSolverHint_ = false;
  bool sawFallback_ = false;
  std::unordered_map<ProofTTKey, ProofTTVal, ProofTTKeyHash> tt_;
};

std::vector<Move> allCheckingMoves(const Position& pos, const std::vector<Move>& legal) {
  std::vector<Move> checks;
  const Color them = ~pos.sideToMove;
  CheckFilter cf(pos);
  for (const Move& m : legal) {
    Position after = pos;
    after.apply(m);
    if (after.royals(them) == 0 || cf.givesCheck(m, after)) checks.push_back(m);
  }
  return checks;
}

}  // namespace

ProofVerifier::ProofVerifier(size_t solverTtMb) : solver_(solverTtMb) {}

bool ProofVerifier::verifyPv(const Game& game, const std::vector<Move>& pv,
                             Outcome expectedOutcome, int* actualPlies) {
  Game g = game;
  if (g.status().outcome != Outcome::Ongoing) {
    if (actualPlies) *actualPlies = 0;
    return pv.empty() && g.status().outcome == expectedOutcome;
  }
  for (size_t i = 0; i < pv.size(); ++i) {
    if (!g.play(pv[i])) return false;
    const Status s = g.status();
    if (s.outcome != Outcome::Ongoing) {
      if (actualPlies) *actualPlies = static_cast<int>(i + 1);
      return (i + 1 == pv.size()) && (s.outcome == expectedOutcome);
    }
  }
  return false;
}

AttackerProofResult ProofVerifier::proveAttackerWin(const Game& game, const ProofConfig& cfg) {
  AttackerProofResult res;
  const Position& pos = game.current();
  const Color us = pos.sideToMove;
  const Color them = ~us;
  const Outcome attWin = (us == Sente) ? Outcome::SenteWins : Outcome::GoteWins;

  ProofState st(game);
  res.attRoyals = pos.royals(us);
  res.defRoyals = pos.royals(them);
  res.repCount = st.currentRepCount();

  const Status rootStatus = st.status();
  if (rootStatus.outcome != Outcome::Ongoing) {
    res.status = "terminal";
    res.verdict = (rootStatus.outcome == attWin) ? ProofVerdict::kProved : ProofVerdict::kDisproved;
    res.rejectReason = "terminal_position";
    return res;
  }

  const std::vector<Move> legal = generateLegal(pos);
  res.legalCount = static_cast<int>(legal.size());
  res.checkingMoves = allCheckingMoves(pos, legal);
  if (res.defRoyals != 1) res.usedFallback = true;

  if (cfg.maxPlies < 1) {
    res.status = "unknown_budget";
    res.verdict = ProofVerdict::kUnknown;
    res.rejectReason = "invalid_max_plies";
    return res;
  }

  BoundedSearch search(us, cfg.nodeLimit, &solver_, cfg.useSolverHints, cfg.solverHintNodes);

  // Iterative deepening over actual ply depths 1 .. cfg.maxPlies.
  // Skip even depths when 4th repetition is mathematically impossible at that depth.
  int completelyDisprovedUpTo = 0;
  bool foundWin = false;
  int foundPlies = 0;
  Move firstWinMove{};
  std::vector<Move> bestPv;
  bool budgetExhausted = false;

  // Depth 1: always full-width (checks all legal moves for 1-ply wins).
  {
    std::vector<Move> wins1;
    for (const Move& m : legal) {
      st.push(m);
      Status s = st.status();
      st.pop();
      if (s.outcome == attWin) wins1.push_back(m);
    }
    if (!wins1.empty()) {
      res.status = "proven_win";
      res.verdict = ProofVerdict::kProved;
      res.plies = 1;
      res.exactShortest = true;
      res.solutionSetComplete = true;
      res.solutions = std::move(wins1);
      res.samplePv = {res.solutions[0]};
      res.nodesUsed = legal.size();
      res.usedFallback = (res.defRoyals != 1);
      return res;
    }
    completelyDisprovedUpTo = 1;
  }

  bool solverNoMateAtMax = false;
  for (int d = 2; d <= cfg.maxPlies; ++d) {
    // Even depths can only produce a new shortest win if a defender reply
    // immediately loses by perpetual check (requires >= 4 occurrences).
    if ((d % 2 == 0) && st.maxPriorCount() <= 1 && (st.historySize() + d < 7)) {
      if (completelyDisprovedUpTo == d - 1) completelyDisprovedUpTo = d;
      continue;
    }

    // Fast path for single-royal defenders at d >= 3: ask MateSolver for a
    // candidate checking move FIRST, and verify it with full-legal-move AND
    // search (covers ALL defender replies, counter-wins, Prince promotions,
    // repetitions). This finds 5- and 7-ply mates even if a deeper full-width
    // disproof would exceed the node budget.
    if (cfg.useSolverHints && d >= 3 && res.defRoyals == 1 && search.nodesUsed() < cfg.nodeLimit) {
      solver_.setMaxPly(d);
      const size_t hintBudget = std::min<size_t>(
          cfg.solverHintNodes, static_cast<size_t>(cfg.nodeLimit - search.nodesUsed()));
      MateAnswer ans = solver_.solve(pos, hintBudget, true);
      if (ans.result == MateResult::kMate && !ans.pv.empty()) {
        const Move hint = ans.pv[0];
        if (isLegal(pos, hint)) {
          search.setNodeLimit(cfg.nodeLimit);
          st.push(hint);
          SearchOut sub = search.proveDefender(st, d - 1);
          st.pop();
          if (sub.verdict == ProofVerdict::kProved) {
            foundWin = true;
            foundPlies = 1 + sub.plies;
            firstWinMove = hint;
            bestPv.clear();
            bestPv.push_back(hint);
            bestPv.insert(bestPv.end(), sub.pv.begin(), sub.pv.end());
            res.usedSolverHint = true;
            break;
          }
        }
      } else if (d == cfg.maxPlies && ans.result == MateResult::kNoMate) {
        solverNoMateAtMax = true;
      }
    }

    if (search.nodesUsed() >= cfg.nodeLimit) {
      budgetExhausted = true;
      continue;  // Keep looping so deeper solver hints (e.g. d=7) can still be verified!
    }

    // Cap per-depth full-width budget when deeper plies remain so a depth-5
    // full-width scan cannot starve a depth-7 solver verification.
    const uint64_t depthCap =
        (d < cfg.maxPlies && d >= 5)
            ? std::min(cfg.nodeLimit, search.nodesUsed() + std::max<uint64_t>(1, (cfg.nodeLimit - search.nodesUsed()) / 2))
            : cfg.nodeLimit;
    search.setNodeLimit(depthCap);

    SearchOut out = search.proveAttacker(st, d);
    if (out.verdict == ProofVerdict::kProved) {
      foundWin = true;
      foundPlies = out.plies;
      firstWinMove = out.pv[0];
      bestPv = std::move(out.pv);
      break;
    }
    if (out.verdict == ProofVerdict::kUnknown) {
      budgetExhausted = true;
      continue;
    }
    if (completelyDisprovedUpTo == d - 1) completelyDisprovedUpTo = d;
  }

  res.disprovedUpTo = completelyDisprovedUpTo;
  res.solverNoMate = solverNoMateAtMax;
  res.usedSolverHint = res.usedSolverHint || search.usedSolverHint();
  res.usedFallback = res.usedFallback || search.sawFallbackCondition();

  if (!foundWin) {
    res.nodesUsed = search.nodesUsed();
    if (budgetExhausted) {
      res.status = "unknown_budget";
      res.verdict = ProofVerdict::kUnknown;
      res.rejectReason = "proof_budget_exhausted";
    } else if (!res.checkingMoves.empty()) {
      res.status = "near_miss";
      res.verdict = ProofVerdict::kDisproved;
    } else {
      res.status = "no_win";
      res.verdict = ProofVerdict::kDisproved;
      res.rejectReason = "no_win_no_check";
    }
    return res;
  }

  // We have a proven win with `firstWinMove` achieving `foundPlies`!
  res.status = "proven_win";
  res.verdict = ProofVerdict::kProved;
  res.plies = foundPlies;
  res.exactShortest = (completelyDisprovedUpTo >= foundPlies - 1);
  res.solutions = {firstWinMove};
  res.samplePv = bestPv;

  // Attempt to prove the shortest solution set complete by testing every
  // other legal move at depth `foundPlies` within `completeNodeLimit`.
  if (res.exactShortest && cfg.completeNodeLimit > 0) {
    const uint64_t compLimit = search.nodesUsed() + cfg.completeNodeLimit;
    search.setNodeLimit(compLimit);
    bool complete = true;
    for (const Move& m : legal) {
      if (m == firstWinMove) continue;
      if (search.nodesUsed() >= compLimit) {
        complete = false;
        break;
      }
      st.push(m);
      SearchOut sub = search.proveDefender(st, res.plies - 1);
      st.pop();
      if (sub.verdict == ProofVerdict::kUnknown) {
        complete = false;
        break;
      }
      if (sub.verdict == ProofVerdict::kProved) {
        const int candPlies = 1 + sub.plies;
        if (candPlies < res.plies) {
          // Found an even shorter winning move!
          res.plies = candPlies;
          res.exactShortest = (completelyDisprovedUpTo >= res.plies - 1);
          res.solutions.clear();
          res.solutions.push_back(m);
          res.samplePv.clear();
          res.samplePv.push_back(m);
          res.samplePv.insert(res.samplePv.end(), sub.pv.begin(), sub.pv.end());
        } else if (candPlies == res.plies) {
          res.solutions.push_back(m);
        }
      }
    }
    res.solutionSetComplete = complete && res.exactShortest;
  } else {
    res.solutionSetComplete = false;
  }

  res.nodesUsed = search.nodesUsed();
  res.usedSolverHint = search.usedSolverHint();
  res.usedFallback = res.usedFallback || search.sawFallbackCondition();

  // Populate verified losing defender child after solutions[0] (if nonterminal).
  if (!res.solutions.empty() && res.plies >= 2) {
    st.push(res.solutions[0]);
    const Status childSt = st.status();
    if (childSt.outcome == Outcome::Ongoing) {
      LosingChildInfo lc;
      lc.valid = true;
      lc.attackerMove = res.solutions[0];
      lc.sfen = toSfen(st.current());
      lc.plies = res.plies - 1;
      lc.exact = res.exactShortest;
      lc.stm = (st.current().sideToMove == Sente) ? 0 : 1;
      lc.repCount = st.currentRepCount();
      lc.attRoyals = st.current().royals(st.current().sideToMove);
      lc.defRoyals = st.current().royals(~st.current().sideToMove);
      lc.legalCount = static_cast<int>(generateLegal(st.current()).size());
      res.losingChild = std::move(lc);
    }
    st.pop();
  }

  return res;
}

DefenderProofResult ProofVerifier::proveDefenderLoss(const Game& game, const ProofConfig& cfg) {
  DefenderProofResult res;
  const Position& pos = game.current();
  const Color def = pos.sideToMove;
  const Color att = ~def;
  const Outcome attWin = (att == Sente) ? Outcome::SenteWins : Outcome::GoteWins;

  ProofState st(game);
  res.stmRoyals = pos.royals(def);
  res.oppRoyals = pos.royals(att);
  res.repCount = st.currentRepCount();

  const Status rootStatus = st.status();
  if (rootStatus.outcome != Outcome::Ongoing) {
    res.status = "terminal";
    res.verdict = (rootStatus.outcome == attWin) ? ProofVerdict::kProved : ProofVerdict::kDisproved;
    res.rejectReason = "terminal_position";
    return res;
  }

  const std::vector<Move> legal = generateLegal(pos);
  res.legalCount = static_cast<int>(legal.size());
  if (cfg.maxPlies < 1) {
    res.status = "unknown_budget";
    res.verdict = ProofVerdict::kUnknown;
    res.rejectReason = "invalid_max_plies";
    return res;
  }

  BoundedSearch search(att, cfg.nodeLimit, &solver_, cfg.useSolverHints, cfg.solverHintNodes);
  SearchOut out = search.proveDefender(st, cfg.maxPlies);
  res.nodesUsed = search.nodesUsed();
  res.verdict = out.verdict;
  if (out.verdict == ProofVerdict::kProved) {
    res.status = "proven_loss";
    res.plies = out.plies;
    res.exact = true;  // proveDefender computes exact minimax worst-case resistance <= maxPlies
    res.samplePv = std::move(out.pv);
  } else if (out.verdict == ProofVerdict::kUnknown) {
    res.status = "unknown_budget";
    res.rejectReason = "proof_budget_exhausted";
  } else {
    res.status = "no_proof";
    res.rejectReason = "defender_has_escape";
  }
  return res;
}

}  // namespace dai
