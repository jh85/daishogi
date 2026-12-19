// Legal move generation for dai shogi (Shogitter rule 49 semantics).

#pragma once

#include <vector>

#include "position.h"

namespace dai {

// All legal moves of the side to move, sorted and without duplicates.
// Empty when either side has no royal piece left (the game is over).
// Repetition is a property of the game history, not of the position; see
// game.h for the game-level termination rules.
std::vector<Move> generateLegal(const Position& pos);

bool isLegal(const Position& pos, const Move& m);

// Number of leaf nodes at the given depth (no repetition handling).
uint64_t perft(const Position& pos, int depth);

// Shared royal-capture / royal-safety predicates (used by MCTS and `play`).
bool capturesLastRoyal(const Position& pos, const Move& m);
bool findRoyalCapture(const Position& pos, const std::vector<Move>& legal,
                      Move* out = nullptr);
std::vector<Move> royalCaptures(const Position& pos, const std::vector<Move>& legal);
bool hangsLastRoyal(const Position& pos, const Move& m);

}  // namespace dai
