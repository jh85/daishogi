// Bounded full-legal-move proof verifier for Dai Shogi puzzles.
//
// Uses exact dai::Game rules and termination adjudication (royal capture of
// ALL enemy royals including King and Prince, no legal moves, fourfold
// repetition, perpetual check, multi-leg Lion moves as one ply, and the
// active promotion / counter-strike rules).
//
// Single-royal MateSolver (src/mate.h) is used ONLY as a fast candidate move
// hint within its contract; every proven win is independently verified by
// covering EVERY legal defender reply (including non-evasions, immediate
// counter-wins, Prince promotions, and repetitions).

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "game.h"
#include "mate.h"

namespace dai {

enum class ProofVerdict {
  kProved,     // Proven win for attacker within the requested ply bound
  kDisproved,  // Proven no win for attacker within the bound (not a loss/draw)
  kUnknown,    // Node budget exhausted before deciding
};

struct ProofConfig {
  int maxPlies = 7;                     // Max actual plies to termination
  uint64_t nodeLimit = 200000;          // Budget to prove or disprove a win
  uint64_t completeNodeLimit = 100000;  // Extra budget to prove shortest set complete
  bool useSolverHints = true;           // Use single-royal MateSolver as hint only
  size_t solverHintNodes = 50000;       // Node limit per MateSolver hint call
};

struct LosingChildInfo {
  bool valid = false;
  Move attackerMove{};
  std::string sfen;
  int plies = 0;         // Proven upper bound / exact actual plies to termination
  bool exact = false;    // True iff plies is exact minimax length
  int stm = 0;           // 0 = Sente, 1 = Gote
  int repCount = 0;      // Prior occurrences of child state in game history
  int attRoyals = 0;     // Side-to-move (defender) royals at child
  int defRoyals = 0;     // Opponent (attacker) royals at child
  int legalCount = 0;
};

struct AttackerProofResult {
  // "proven_win" | "near_miss" | "no_win" | "unknown_budget" | "terminal"
  std::string status;
  ProofVerdict verdict = ProofVerdict::kUnknown;
  int plies = 0;                     // Actual plies to termination (incl. capture)
  bool exactShortest = false;        // True iff every depth < plies was disproved
  bool solutionSetComplete = false;  // True iff exactShortest & all moves checked
  std::vector<Move> solutions;       // All shortest winning moves if complete, else found move(s)
  std::vector<Move> samplePv;        // Verified legal PV from root to termination
  std::vector<Move> checkingMoves;   // All legal moves attacking an enemy royal
  LosingChildInfo losingChild;       // Verified losing defender child (if nonterminal)
  uint64_t nodesUsed = 0;
  int disprovedUpTo = 0;             // Deepest ply completely disproved full-width
  bool solverNoMate = false;         // True if single-royal MateSolver proved kNoMate at maxPlies
  bool usedSolverHint = false;
  bool usedFallback = false;         // True if multi-royal, quiet win, or non-solver path
  int attRoyals = 0;
  int defRoyals = 0;
  int legalCount = 0;
  int repCount = 0;
  std::string rejectReason;
};

struct DefenderProofResult {
  // "proven_loss" | "no_proof" | "unknown_budget" | "terminal"
  std::string status;
  ProofVerdict verdict = ProofVerdict::kUnknown;
  int plies = 0;                     // Actual plies to termination (max over replies)
  bool exact = false;
  std::vector<Move> samplePv;        // Verified legal PV from defender node to termination
  uint64_t nodesUsed = 0;
  int stmRoyals = 0;
  int oppRoyals = 0;
  int legalCount = 0;
  int repCount = 0;
  std::string rejectReason;
};

class ProofVerifier {
 public:
  explicit ProofVerifier(size_t solverTtMb = 16);

  // Prove whether side to move at `game.current()` has a forced win within
  // `cfg.maxPlies` actual plies under exact dai::Game rules and history.
  AttackerProofResult proveAttackerWin(const Game& game, const ProofConfig& cfg);

  // Prove whether side to move at `game.current()` (defender) loses against
  // every legal reply within `cfg.maxPlies` actual plies under exact dai::Game rules.
  DefenderProofResult proveDefenderLoss(const Game& game, const ProofConfig& cfg);

  // Replay `pv` on `game` and verify every move is legal and ends in `expectedOutcome`.
  static bool verifyPv(const Game& game, const std::vector<Move>& pv,
                       Outcome expectedOutcome, int* actualPlies = nullptr);

 private:
  MateSolver solver_;
};

}  // namespace dai
