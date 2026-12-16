#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::program {

inline constexpr int64_t kDefaultChatTurnToken = 248045;
inline constexpr int64_t kDefaultSystemRoleToken = 8678;
inline constexpr int64_t kDefaultDeveloperRoleToken = 33259;

inline bool is_leading_system_role_token(int64_t role_token, int64_t turn_token, int64_t system_role_token = -1) {
    if (system_role_token >= 0) return role_token == system_role_token;
    if (turn_token == kDefaultChatTurnToken) {
        return role_token == kDefaultSystemRoleToken || role_token == kDefaultDeveloperRoleToken;
    }
    return false;
}

inline int64_t prompt_cache_root_boundary(const std::vector<int64_t>& ids, int64_t last_turn, int64_t turn_token,
                                          int64_t prompt_cache_root, int64_t system_role_token = -1) {
    if (prompt_cache_root <= 0 || turn_token < 0 || last_turn <= 1 || last_turn > int64_t(ids.size())) return -1;
    const bool leading_system =
        ids[0] == turn_token && is_leading_system_role_token(ids[1], turn_token, system_role_token);
    if (leading_system) {
        for (int64_t i = 1; i < last_turn; ++i) {
            if (ids[std::size_t(i)] != turn_token) continue;
            if (i + 1 < last_turn &&
                is_leading_system_role_token(ids[std::size_t(i + 1)], turn_token, system_role_token)) {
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

}  // namespace strata::program
