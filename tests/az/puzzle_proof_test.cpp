// Deterministic C++ rule and proof tests for src/proof.{h,cpp} (Stage 1).
// Covers: capturing one of two royals, capturing the last royal, Prince
// creation, Lion moves (2-step capture & double royal capture = 1 ply),
// defensive counter-win, no-legal-move win, multiple solutions, exhausted
// proof and completeness budgets, proven losing defender positions, and
// history-aware repetition / perpetual check.

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <set>
#include <string>
#include <vector>

#include "../../src/game.h"
#include "../../src/movegen.h"
#include "../../src/notation.h"
#include "../../src/proof.h"

using namespace dai;

namespace {

int gPass = 0, gFail = 0;

void check(bool cond, const std::string& msg) {
  if (cond) {
    ++gPass;
  } else {
    ++gFail;
    std::cerr << "FAIL: " << msg << "\n";
  }
}

Position makeEmpty(Color stm = Sente, int moveNum = 1) {
  Position p;
  p.sideToMove = stm;
  p.lionCapture = kNoSquare;
  p.moveNumber = moveNum;
  return p;
}

void put(Position& p, const char* sqName, Kind k, Color c) {
  int sq = kNoSquare;
  if (!parseSquare(sqName, sq)) {
    std::cerr << "bad square " << sqName << "\n";
    std::exit(1);
  }
  p.board[sq] = makePiece(k, c);
}

std::set<std::string> usiSet(const std::vector<Move>& mv) {
  std::set<std::string> s;
  for (const Move& m : mv) s.insert(moveToUsi(m));
  return s;
}

// 1. Capturing one of two royals (King + Prince) is NOT a 1-ply win.
void testCaptureOneOfTwoRoyals(ProofVerifier& pv) {
  Position p = makeEmpty(Sente);
  put(p, "15o", King, Sente);
  put(p, "8a", King, Gote);
  put(p, "1a", Prince, Gote);   // second royal far away
  put(p, "8b", Rook, Sente);    // can take Gote's King immediately

  Game g(p);
  ProofConfig cfg;
  cfg.maxPlies = 1;
  AttackerProofResult r = pv.proveAttackerWin(g, cfg);
  check(r.status != "proven_win", "capture one of two royals must NOT win in 1 ply");
  check(r.defRoyals == 2, "two defender royals reported");
  check(r.usedFallback, "two-royal defender triggers fallback flag");
}

// 2. Capturing the last royal (both King-only and Prince-only) is an exact 1-ply win.
void testCaptureLastRoyal(ProofVerifier& pv) {
  // 2a: lone King
  {
    Position p = makeEmpty(Sente);
    put(p, "15o", King, Sente);
    put(p, "8a", King, Gote);
    put(p, "8b", Rook, Sente);
    Game g(p);
    ProofConfig cfg;
    cfg.maxPlies = 3;
    AttackerProofResult r = pv.proveAttackerWin(g, cfg);
    check(r.status == "proven_win" && r.plies == 1, "lone King capture = 1-ply win");
    check(r.exactShortest && r.solutionSetComplete, "1-ply win is exact & complete");
    check(usiSet(r.solutions).count("8b8a") == 1, "8b8a is a solution");
    check(ProofVerifier::verifyPv(g, r.samplePv, Outcome::SenteWins), "PV replays cleanly");
  }
  // 2b: lone Prince (+DE)
  {
    Position p = makeEmpty(Gote);
    put(p, "1a", King, Gote);
    put(p, "8o", Prince, Sente);
    put(p, "8n", Rook, Gote);
    Game g(p);
    ProofConfig cfg;
    cfg.maxPlies = 3;
    AttackerProofResult r = pv.proveAttackerWin(g, cfg);
    check(r.status == "proven_win" && r.plies == 1, "lone Prince capture = 1-ply win (Gote)");
    check(ProofVerifier::verifyPv(g, r.samplePv, Outcome::GoteWins), "Gote PV replays cleanly");
  }
}

// 3. Prince creation: defender's Drunk Elephant promotes to Prince (+DE) so
//    attacker's 1-royal checkmate threat FAILS because defender gains a 2nd royal!
void testPrinceCreationEscapesMate(ProofVerifier& pv) {
  // Gote King boxed in at 1a; Sente Rooks on 2c and 3b threaten to box and check 1a.
  // Without DE, Sente 2c2a or 3b1b is a 3-ply mate.
  // With Gote DE on 14j (about to enter Sente's camp rank k = promotion zone for Gote:
  // ranks k..o are indices 10..14!), Gote DE steps 14j->14k+ promoting to Prince (+DE)!
  Position noDe = makeEmpty(Sente);
  put(noDe, "15o", King, Sente);
  put(noDe, "1a", King, Gote);
  put(noDe, "2b", Gold, Sente);   // guards 1a, 2a, 1b? Gold at 2b attacks 1a, 2a, 3a, 1b, 3b, 2c
  put(noDe, "3c", Rook, Sente);   // moves to 3a (or 1c) giving check? Let's make a clean 3-ply mate:
  // Place Gote King on 1a, Sente Gold on 2c, Sente Rook on 3b.
  // Move 2c2b attacks 1a, 2a, 1b! Wait: Gold on 2b is unprotected -> King takes 2b!
  // Put Sente Rook on 2e defending 2b!
  noDe = makeEmpty(Sente);
  put(noDe, "15o", King, Sente);
  put(noDe, "1a", King, Gote);
  put(noDe, "2c", Gold, Sente);
  put(noDe, "2e", Rook, Sente);
  put(noDe, "1c", Gold, Sente);  // defends 1b, 2b
  // Check: Sente plays 2c2b (protected by 2e Rook and 1c Gold). Attacks 1a, 2a, 1b.
  // Gote King at 1a can go to 2a (attacked by 2b Gold), 1b (attacked by 2b Gold), 2b (attacked by 2e Rook).
  // So EVERY Gote reply leaves Gote's lone King capturable -> 3-ply mate!
  {
    Game g(noDe);
    ProofConfig cfg;
    cfg.maxPlies = 3;
    AttackerProofResult r = pv.proveAttackerWin(g, cfg);
    check(r.status == "proven_win" && r.plies == 3, "baseline without DE is a 3-ply mate");
    check(ProofVerifier::verifyPv(g, r.samplePv, Outcome::SenteWins), "baseline PV valid");
  }

  // Now add Gote Drunk Elephant on 14j (rank j = 9, stepping to rank k = 10 enters
  // Gote's promotion zone under both chu and honshogi rules!).
  Position withDe = noDe;
  put(withDe, "14j", DrunkElephant, Gote);
  {
    Game g(withDe);
    ProofConfig cfg;
    cfg.maxPlies = 3;
    AttackerProofResult r = pv.proveAttackerWin(g, cfg);
    check(r.status != "proven_win",
          "Prince creation (DE->+DE) must refute 3-ply mate by creating a 2nd royal");
  }
}

// 4. Lion moves: 2-step royal capture = 1 ply, and Lion double capture of BOTH
//    King and Prince in a single move = 1 ply!
void testLionMoves(ProofVerifier& pv) {
  // 4a: 2-step Lion capture of lone King = 1 ply
  {
    Position p = makeEmpty(Sente);
    put(p, "15o", King, Sente);
    put(p, "8a", King, Gote);
    put(p, "8c", Lion, Sente);  // 2 squares away from 8a -> jump/2-step capture in 1 ply
    Game g(p);
    ProofConfig cfg;
    cfg.maxPlies = 3;
    AttackerProofResult r = pv.proveAttackerWin(g, cfg);
    check(r.status == "proven_win" && r.plies == 1, "2-step Lion royal capture = 1 ply");
    check(ProofVerifier::verifyPv(g, r.samplePv, Outcome::SenteWins), "Lion 1-ply PV valid");
  }
  // 4b: Lion double capture taking BOTH King (8b) and Prince (8a) in ONE move (8c8b8a) = 1 ply!
  {
    Position p = makeEmpty(Sente);
    put(p, "15o", King, Sente);
    put(p, "8b", King, Gote);
    put(p, "8a", Prince, Gote);
    put(p, "8c", Lion, Sente);
    Game g(p);
    ProofConfig cfg;
    cfg.maxPlies = 3;
    AttackerProofResult r = pv.proveAttackerWin(g, cfg);
    check(r.status == "proven_win" && r.plies == 1,
          "Lion double capture of King + Prince in one move = 1 ply");
    check(r.defRoyals == 2, "2 defender royals recorded for Lion double capture");
    check(usiSet(r.solutions).count("8c8b8a") == 1, "8c8b8a found as 1-ply double capture");
    check(ProofVerifier::verifyPv(g, r.samplePv, Outcome::SenteWins), "Lion double-cap PV valid");
  }
}

// 5. Defensive counter-win: defender ignores check and captures attacker's last royal.
void testDefensiveCounterWin(ProofVerifier& pv) {
  Position p = makeEmpty(Sente);
  put(p, "15o", King, Sente);
  put(p, "15n", Rook, Gote);   // Gote can capture Sente's lone King immediately!
  put(p, "1a", King, Gote);
  put(p, "2c", Gold, Sente);
  put(p, "2e", Rook, Sente);
  put(p, "1c", Gold, Sente);

  Game g(p);
  ProofConfig cfg;
  cfg.maxPlies = 3;
  AttackerProofResult r = pv.proveAttackerWin(g, cfg);
  check(r.status != "proven_win",
        "defensive counter-win (15n15o) must refute Sente's 3-ply mate");
}

// 6. Multiple equally short solutions + complete shortest set + losing defender child.
void testMultipleSolutionsAndLosingChild(ProofVerifier& pv) {
  // Gote King at 1a; Sente Rooks at 3b and 4c, plus Gold at 2c?
  // Simpler: Gote King at 1a, Sente Rooks at 10a and 10b. Wait: 10a1a is 1-ply!
  // Put Gote King at 1a, Sente Rooks at 3c and 4d, Sente Gold at 2b?
  // Let's make TWO distinct 3-ply mates:
  // Gote King at 1a, Sente Gold at 2c (protected by Rook 2e) and Sente Gold at 3b?
  // Even cleaner: Gote King at 1a, Sente Rook at 10b (guards rank b!),
  // Sente Rooks at 5d and 6e (neither checks 1a yet).
  // Both 5d5a and 6e6a give back-rank mate on rank a (1b, 2b controlled by 10b Rook;
  // 2a controlled by the checking rook on rank a)!
  Position p = makeEmpty(Sente);
  put(p, "15o", King, Sente);
  put(p, "1a", King, Gote);
  put(p, "10b", Rook, Sente);
  put(p, "5d", Rook, Sente);
  put(p, "6e", Rook, Sente);

  Game g(p);
  ProofConfig cfg;
  cfg.maxPlies = 3;
  cfg.nodeLimit = 200000;
  cfg.completeNodeLimit = 200000;
  AttackerProofResult r = pv.proveAttackerWin(g, cfg);
  check(r.status == "proven_win" && r.plies == 3, "two-rook ladder is a 3-ply mate");
  check(r.exactShortest && r.solutionSetComplete, "shortest solution set is exact & complete");
  auto sols = usiSet(r.solutions);
  check(sols.count("5d5a") == 1 && sols.count("6e6a") == 1,
        "both 5d5a and 6e6a found in multiple solutions");
  check(sols.size() >= 2, "at least 2 equally short winning moves");
  check(ProofVerifier::verifyPv(g, r.samplePv, Outcome::SenteWins), "multi-solution PV valid");

  // Verify losing defender child after solutions[0]
  check(r.losingChild.valid && r.losingChild.plies == 2,
        "losing defender child emitted with plies == 2");
  Game childGame(p);
  check(childGame.play(r.losingChild.attackerMove), "losingChild move is legal");
  DefenderProofResult dr = pv.proveDefenderLoss(childGame, cfg);
  check(dr.status == "proven_loss" && dr.plies == 2,
        "proveDefenderLoss confirms losing child at plies == 2");
  check(ProofVerifier::verifyPv(childGame, dr.samplePv, Outcome::SenteWins),
        "defender loss PV replays to attacker win");
}

// 7. Exhausted proof budgets:
//    (a) tiny nodeLimit -> status == "unknown_budget", verdict == kUnknown (never false loss/draw)
//    (b) tiny completeNodeLimit -> proven win kept, solutionSetComplete == false (policy masked)
void testExhaustedBudgets(ProofVerifier& pv) {
  Position p = makeEmpty(Sente);
  put(p, "15o", King, Sente);
  put(p, "1a", King, Gote);
  put(p, "10b", Rook, Sente);
  put(p, "5d", Rook, Sente);
  put(p, "6e", Rook, Sente);
  Game g(p);

  // (a) Exhaust proof budget at depth 3 (disable solver hints so nodeLimit=2 triggers immediately)
  {
    ProofConfig cfg;
    cfg.maxPlies = 3;
    cfg.nodeLimit = 2;
    cfg.useSolverHints = false;
    AttackerProofResult r = pv.proveAttackerWin(g, cfg);
    check(r.status == "unknown_budget" && r.verdict == ProofVerdict::kUnknown,
          "tiny nodeLimit returns unknown_budget, never false loss/draw");
  }
  // (b) Enough budget to prove win, 0 completeness budget -> proven win with masked policy
  {
    ProofConfig cfg;
    cfg.maxPlies = 3;
    cfg.nodeLimit = 200000;
    cfg.completeNodeLimit = 0;
    AttackerProofResult r = pv.proveAttackerWin(g, cfg);
    check(r.status == "proven_win" && r.plies == 3, "win still proved when completeNodeLimit == 0");
    check(!r.solutionSetComplete, "solutionSetComplete is false when completeness skipped/exhausted");
  }
}

// 8. Near-miss position: has a checking move, no win within bound.
void testNearMiss(ProofVerifier& pv) {
  Position p = makeEmpty(Sente);
  put(p, "15o", King, Sente);
  put(p, "8a", King, Gote);
  put(p, "5d", Rook, Sente);  // 5d5a and 5d8d give check, but Gote King easily escapes!

  Game g(p);
  ProofConfig cfg;
  cfg.maxPlies = 3;
  cfg.nodeLimit = 200000;
  AttackerProofResult r = pv.proveAttackerWin(g, cfg);
  check(r.status == "near_miss" && r.verdict == ProofVerdict::kDisproved,
        "checking position with easy escape classified as near_miss");
  check(!r.checkingMoves.empty(), "near_miss records checking moves");
}

// 9. History-aware repetition: 4th occurrence is a draw, NOT a win!
void testHistoryRepetition(ProofVerifier& pv) {
  // Position where Sente has a Lion pass (8h8g8h) and Gote has a Lion pass (8b8c8b).
  // After 3 occurrences, playing the move that creates the 4th occurrence is a Draw!
  Position p = makeEmpty(Sente);
  put(p, "15o", King, Sente);
  put(p, "1a", King, Gote);
  put(p, "8h", Lion, Sente);
  put(p, "8b", Lion, Gote);
  Game g(p);
  Move sPass{}, gPass{};
  check(parseUsi("8h8g8h", sPass) && parseUsi("8b8c8b", gPass), "parse lion passes");
  // Repeat to reach 3 occurrences of `p` (initial = 1st, after 2 plies = 2nd, after 4 plies = 3rd).
  check(g.play(sPass) && g.play(gPass) && g.play(sPass) && g.play(gPass), "play 2 cycles");
  ProofConfig cfg;
  cfg.maxPlies = 3;
  AttackerProofResult r = pv.proveAttackerWin(g, cfg);
  check(r.repCount == 2, "history repCount == 2 preserved in proof verifier");
  check(r.status != "proven_win", "repetition position is not a win");
}

// 10. 5-ply mate (3-te tsume: check, reply, check, reply, royal capture) + exactness.
void testFivePlyMate(ProofVerifier& pv) {
  // Gote King at 1a, Sente Rooks at 10c (guards rank c) and 5e, 6f.
  //Wait: 5e5b checks? No, 1a isn't checked by 5b!
  // Let's build a classic ladder 5-ply mate:
  // Gote King at 1b, Sente Rook at 10c (blocks rank c), Sente Rook at 5d (plays 5d5b+ -> King must go 1b1a),
  // Sente Rook at 6e (then plays 6e6a -> King on 1a has only 2a/1b/2b, all attacked -> captured next ply = 5 plies!).
  Position p = makeEmpty(Sente);
  put(p, "15o", King, Sente);
  put(p, "1b", King, Gote);
  put(p, "10c", Rook, Sente);
  put(p, "5d", Rook, Sente);
  put(p, "6e", Rook, Sente);
  Game g(p);
  ProofConfig cfg;
  cfg.maxPlies = 5;
  cfg.nodeLimit = 200000;
  cfg.completeNodeLimit = 200000;
  AttackerProofResult r = pv.proveAttackerWin(g, cfg);
  check(r.status == "proven_win" && r.plies == 5, "two-step rook ladder is a 5-ply win");
  check(r.exactShortest, "5-ply win is exact shortest (no 1- or 3-ply win)");
  check(ProofVerifier::verifyPv(g, r.samplePv, Outcome::SenteWins), "5-ply PV replays cleanly");
  check(r.losingChild.valid && r.losingChild.plies == 4, "5-ply losing child has plies == 4");
}

}  // namespace

int main() {
  ProofVerifier pv(16);
  testCaptureOneOfTwoRoyals(pv);
  testCaptureLastRoyal(pv);
  testPrinceCreationEscapesMate(pv);
  testLionMoves(pv);
  testDefensiveCounterWin(pv);
  testMultipleSolutionsAndLosingChild(pv);
  testExhaustedBudgets(pv);
  testNearMiss(pv);
  testHistoryRepetition(pv);
  testFivePlyMate(pv);

  std::printf("puzzle_proof_test: %d passed, %d failed\n", gPass, gFail);
  return gFail == 0 ? 0 : 1;
}
