#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::program {

inline constexpr int64_t kDefaultChatTurnToken = 248045;       // <|im_start|>
inline constexpr int64_t kDefaultSystemRoleToken = 8678;       // "system"
inline constexpr int64_t kDefaultDeveloperRoleToken = 33259;   // "developer"
inline constexpr int64_t kDefaultRoleDelimToken = 198;         // "\n"
inline constexpr int64_t kDefaultRoleDoubleDelimToken = 271;   // "\n\n"

struct PromptCacheRootConfig {
    // Dedicated leading-system role tokens, completely independent of --tail-role-token.
    // Empty uses Qwen4 defaults {system, developer} when turn_token == kDefaultChatTurnToken.
    std::vector<int64_t> leading_role_tokens;
    // Optional role-header delimiter tokens immediately following the role token.
    // Empty uses Qwen4 defaults {\n, \n\n} when turn_token == kDefaultChatTurnToken.
    std::vector<int64_t> role_delim_tokens;
    bool check_role_delim = true;
    // Explicit BOS token ID allowed at index 0 before the first turn (-1 = never skip an arbitrary leading token).
    int64_t bos_token = -1;
    // When true, allow leading role-delimiter tokens (e.g. "\n") before the first turn (default false).
    bool allow_leading_delims = false;
};

inline bool is_leading_system_role_token(int64_t role_token, int64_t turn_token,
                                         const PromptCacheRootConfig& cfg = {}) {
    if (!cfg.leading_role_tokens.empty()) {
        return std::find(cfg.leading_role_tokens.begin(), cfg.leading_role_tokens.end(), role_token) !=
               cfg.leading_role_tokens.end();
    }
    if (turn_token == kDefaultChatTurnToken) {
        return role_token == kDefaultSystemRoleToken || role_token == kDefaultDeveloperRoleToken;
    }
    return false;
}

inline bool is_role_delim_token(int64_t token, int64_t turn_token, const PromptCacheRootConfig& cfg = {}) {
    if (!cfg.role_delim_tokens.empty()) {
        return std::find(cfg.role_delim_tokens.begin(), cfg.role_delim_tokens.end(), token) !=
               cfg.role_delim_tokens.end();
    }
    if (turn_token == kDefaultChatTurnToken) {
        return token == kDefaultRoleDelimToken || token == kDefaultRoleDoubleDelimToken;
    }
    return false;
}

inline bool has_role_delim_requirement(int64_t turn_token, const PromptCacheRootConfig& cfg) {
    if (!cfg.check_role_delim) return false;
    return !cfg.role_delim_tokens.empty() || turn_token == kDefaultChatTurnToken;
}

inline bool is_leading_system_turn_header(const std::vector<int64_t>& ids, int64_t pos, int64_t last_turn,
                                          int64_t turn_token, const PromptCacheRootConfig& cfg = {}) {
    if (pos < 0 || pos + 1 >= last_turn || last_turn > int64_t(ids.size())) return false;
    if (ids[std::size_t(pos)] != turn_token) return false;
    if (!is_leading_system_role_token(ids[std::size_t(pos + 1)], turn_token, cfg)) return false;
    if (!has_role_delim_requirement(turn_token, cfg)) return true;
    if (pos + 2 >= last_turn) return false;
    return is_role_delim_token(ids[std::size_t(pos + 2)], turn_token, cfg);
}

inline int64_t prompt_cache_root_boundary(const std::vector<int64_t>& ids, int64_t last_turn, int64_t turn_token,
                                          int64_t prompt_cache_root, const PromptCacheRootConfig& cfg = {}) {
    if (prompt_cache_root <= 0 || turn_token < 0 || last_turn <= 1 || last_turn > int64_t(ids.size())) return -1;

    // Skip ONLY an explicitly configured BOS token at index 0 (and optional leading role-delimiter
    // tokens when allow_leading_delims is explicitly enabled). Never skip arbitrary unknown tokens.
    int64_t start = 0;
    if (cfg.bos_token >= 0 && start < last_turn && ids[std::size_t(start)] == cfg.bos_token &&
        ids[std::size_t(start)] != turn_token) {
        ++start;
    }
    if (cfg.allow_leading_delims) {
        while (start < last_turn && ids[std::size_t(start)] != turn_token &&
               is_role_delim_token(ids[std::size_t(start)], turn_token, cfg)) {
            ++start;
        }
    }

    const bool leading_system = is_leading_system_turn_header(ids, start, last_turn, turn_token, cfg);
    if (leading_system) {
        for (int64_t i = start + 1; i < last_turn; ++i) {
            if (ids[std::size_t(i)] != turn_token) continue;
            if (is_leading_system_turn_header(ids, i, last_turn, turn_token, cfg)) {
                continue;
            }
            return i >= prompt_cache_root ? i : -1;
        }
        return -1;
    }

    for (int64_t i = 1; i < last_turn; ++i) {
        if (ids[std::size_t(i)] == turn_token) {
            return i >= prompt_cache_root ? i : -1;
        }
    }
    return -1;
}

inline std::vector<int64_t> build_prompt_checkpoint_cuts(int64_t reread_to, int64_t root_at, int64_t message_at,
                                                         int64_t turn_at, int64_t pin_at, int64_t prompt_end) {
    std::vector<int64_t> cuts;
    if (prompt_end < 0) return cuts;
    cuts.reserve(6);
    auto add = [&](int64_t pos) {
        if (pos >= 0 && pos <= prompt_end) cuts.push_back(pos);
    };
    add(reread_to);
    add(root_at);
    add(message_at);
    add(turn_at);
    add(pin_at);
    add(prompt_end);
    std::sort(cuts.begin(), cuts.end());
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
    return cuts;
}

}  // namespace strata::program
