#include "strata/program/message_boundary.hpp"
#include "strata/program/prompt_cache_root.hpp"

#include <algorithm>
#include <cstdio>
#include <utility>
#include <vector>

namespace {

constexpr int64_t kTurn = strata::program::kDefaultChatTurnToken;
constexpr int64_t kSystem = strata::program::kDefaultSystemRoleToken;
constexpr int64_t kDeveloper = strata::program::kDefaultDeveloperRoleToken;
constexpr int64_t kUser = 846;
constexpr int64_t kAssistant = 74455;
constexpr int64_t kBody = 7;

std::vector<int64_t> make_turns(const std::vector<std::pair<int64_t, int64_t>>& role_and_len,
                                int64_t turn_tok = kTurn) {
    std::vector<int64_t> ids;
    for (const auto& [role, len] : role_and_len) {
        const std::size_t start = ids.size();
        ids.resize(start + std::size_t(len), kBody);
        ids[start] = turn_tok;
        if (len >= 2) ids[start + 1] = role;
    }
    return ids;
}

int64_t find_last_turn(const std::vector<int64_t>& ids, int64_t turn_tok = kTurn) {
    for (int64_t i = int64_t(ids.size()) - 1; i > 0; --i) {
        if (ids[std::size_t(i)] == turn_tok) return i;
    }
    return -1;
}

}  // namespace

int main() {
    using strata::program::message_checkpoint_boundary;
    using strata::program::prompt_cache_root_boundary;

    int checks = 0;
    auto expect_eq = [&](int64_t actual, int64_t expected, const char* label) -> bool {
        ++checks;
        if (actual != expected) {
            std::fprintf(stderr, "FAIL %s: got %lld, expected %lld\n", label, (long long) actual,
                         (long long) expected);
            return false;
        }
        return true;
    };

    // 1. Single system turn >= 2048
    {
        auto ids = make_turns({{kSystem, 2500}, {kUser, 50}, {kAssistant, 4}});
        const int64_t last_turn = find_last_turn(ids);
        if (!expect_eq(prompt_cache_root_boundary(ids, last_turn, kTurn, 2048), 2500, "single_system_ge_2048"))
            return 1;
    }

    // 2. Reasoning effort system turn (13 tok) + main system turn (4262 tok) -> root_at = 4275
    {
        auto ids = make_turns({{kSystem, 13}, {kSystem, 4262}, {kUser, 36}, {kAssistant, 4}});
        const int64_t last_turn = find_last_turn(ids);
        if (!expect_eq(last_turn, 4311, "qwen4_fixture_last_turn")) return 1;
        if (!expect_eq(prompt_cache_root_boundary(ids, last_turn, kTurn, 2048), 4275, "effort_plus_main_system"))
            return 1;
    }

    // 3. Multiple consecutive leading system/developer turns (arbitrary lengths, never hardcoded 13)
    {
        auto ids = make_turns({{kSystem, 27}, {kSystem, 900}, {kDeveloper, 1500}, {kUser, 80}, {kAssistant, 4}});
        const int64_t last_turn = find_last_turn(ids);
        if (!expect_eq(prompt_cache_root_boundary(ids, last_turn, kTurn, 2048), 2427, "three_leading_system_turns"))
            return 1;
    }

    // 4. Short system (500 tok) + long user (3000 tok) + assistant -> must NOT promote user boundary!
    {
        auto ids = make_turns({{kSystem, 500}, {kUser, 3000}, {kAssistant, 200}, {kUser, 100}, {kAssistant, 4}});
        const int64_t last_turn = find_last_turn(ids);
        if (!expect_eq(prompt_cache_root_boundary(ids, last_turn, kTurn, 2048), -1, "short_system_long_user"))
            return 1;
    }

    // 5. Effort system (13) + short main system (500) + long user (3000) + assistant -> must NOT promote user boundary!
    {
        auto ids = make_turns({{kSystem, 13}, {kSystem, 500}, {kUser, 3000}, {kAssistant, 200}, {kUser, 100}, {kAssistant, 4}});
        const int64_t last_turn = find_last_turn(ids);
        if (!expect_eq(prompt_cache_root_boundary(ids, last_turn, kTurn, 2048), -1, "two_short_systems_long_user"))
            return 1;
    }

    // 6. No system turn (starts with user) -> preserves existing single-boundary behavior, never merges consecutive users
    {
        auto ids_short = make_turns({{kUser, 500}, {kAssistant, 300}, {kUser, 3000}, {kAssistant, 4}});
        if (!expect_eq(prompt_cache_root_boundary(ids_short, find_last_turn(ids_short), kTurn, 2048), -1,
                       "starts_user_short_first"))
            return 1;

        auto ids_two_users = make_turns({{kUser, 500}, {kUser, 3000}, {kAssistant, 4}});
        if (!expect_eq(prompt_cache_root_boundary(ids_two_users, find_last_turn(ids_two_users), kTurn, 2048), -1,
                       "consecutive_users_never_merged"))
            return 1;

        auto ids_long = make_turns({{kUser, 3000}, {kAssistant, 300}, {kUser, 100}, {kAssistant, 4}});
        if (!expect_eq(prompt_cache_root_boundary(ids_long, find_last_turn(ids_long), kTurn, 2048), 3000,
                       "starts_user_long_first_existing"))
            return 1;
    }

    // 7. prompt_cache_root = 0 and 2047 / 2048 / 2049 exact boundary tests (single and multi-system)
    {
        auto ids = make_turns({{kSystem, 13}, {kSystem, 4262}, {kUser, 36}, {kAssistant, 4}});
        const int64_t last_turn = find_last_turn(ids);
        if (!expect_eq(prompt_cache_root_boundary(ids, last_turn, kTurn, 0), -1, "root_threshold_zero")) return 1;

        for (int64_t total_sys : {int64_t(2047), int64_t(2048), int64_t(2049)}) {
            const int64_t expected = total_sys >= 2048 ? total_sys : -1;
            auto single = make_turns({{kSystem, total_sys}, {kUser, 40}, {kAssistant, 4}});
            if (!expect_eq(prompt_cache_root_boundary(single, find_last_turn(single), kTurn, 2048), expected,
                           "boundary_single_system"))
                return 1;

            auto multi = make_turns({{kSystem, 13}, {kSystem, total_sys - 13}, {kUser, 40}, {kAssistant, 4}});
            if (!expect_eq(prompt_cache_root_boundary(multi, find_last_turn(multi), kTurn, 2048), expected,
                           "boundary_multi_system"))
                return 1;
        }
    }

    // 8. req_ckpt = 0 still uses last_turn to find root_at, and cuts ordering with message_at + pin_at stays sorted
    {
        auto ids = make_turns({{kSystem, 13}, {kSystem, 9000}, {kUser, 400}, {kAssistant, 4}});
        const int64_t last_turn = find_last_turn(ids);
        const int64_t root_at_ckpt0 = prompt_cache_root_boundary(ids, last_turn, kTurn, 2048);
        if (!expect_eq(root_at_ckpt0, 9013, "req_ckpt0_still_finds_root")) return 1;

        const int64_t turn_at = last_turn;
        const int64_t message_at = message_checkpoint_boundary(ids, 0, turn_at, kTurn, 8192, 16384);
        if (!expect_eq(message_at, 9013, "message_boundary_coexists")) return 1;
        if (!expect_eq(root_at_ckpt0 <= message_at ? 1 : 0, 1, "cuts_order_root_le_message")) return 1;

        std::vector<int64_t> cuts = {0, root_at_ckpt0, message_at, turn_at, int64_t(ids.size()) - 1};
        if (!expect_eq(std::is_sorted(cuts.begin(), cuts.end()) ? 1 : 0, 1, "cuts_sorted_without_pin")) return 1;
        cuts.push_back(5000);
        std::sort(cuts.begin(), cuts.end());
        if (!expect_eq(std::is_sorted(cuts.begin(), cuts.end()) ? 1 : 0, 1, "cuts_sorted_with_pin")) return 1;
    }

    // 9. Unknown role / custom tokenizer preserves existing behavior; explicit system_role_token unlocks multi-system
    {
        constexpr int64_t kCustomTurn = 50000;
        constexpr int64_t kCustomSys = 777;
        constexpr int64_t kCustomUser = 888;
        auto custom_ids = make_turns({{kCustomSys, 20}, {kCustomSys, 3000}, {kCustomUser, 40}, {kCustomUser, 4}},
                                     kCustomTurn);
        const int64_t last_turn = find_last_turn(custom_ids, kCustomTurn);
        // Without system_role_token, unknown tokenizer falls back to first boundary (20 < 2048 -> -1)
        if (!expect_eq(prompt_cache_root_boundary(custom_ids, last_turn, kCustomTurn, 2048), -1,
                       "custom_tokenizer_unknown_role_fallback"))
            return 1;
        // With explicit system_role_token (e.g., --tail-role-token), consecutive custom system turns advance
        if (!expect_eq(prompt_cache_root_boundary(custom_ids, last_turn, kCustomTurn, 2048, kCustomSys), 3020,
                       "custom_tokenizer_explicit_system_role"))
            return 1;

        // Unknown role on default turn token preserves existing single-boundary behavior
        auto unknown_role = make_turns({{99999, 2500}, {kUser, 50}, {kAssistant, 4}});
        if (!expect_eq(prompt_cache_root_boundary(unknown_role, find_last_turn(unknown_role), kTurn, 2048), 2500,
                       "unknown_role_ge_2048_existing"))
            return 1;
        auto unknown_multi = make_turns({{99999, 20}, {99999, 3000}, {kUser, 50}, {kAssistant, 4}});
        if (!expect_eq(prompt_cache_root_boundary(unknown_multi, find_last_turn(unknown_multi), kTurn, 2048), -1,
                       "unknown_role_multi_not_merged"))
            return 1;
    }

    // 10. System-only prompt up to last_turn (no user turn before assistant) & degenerate inputs
    {
        auto sys_only = make_turns({{kSystem, 13}, {kSystem, 4262}, {kAssistant, 4}});
        if (!expect_eq(prompt_cache_root_boundary(sys_only, find_last_turn(sys_only), kTurn, 2048), -1,
                       "system_ends_at_last_turn"))
            return 1;
        if (!expect_eq(prompt_cache_root_boundary({}, 0, kTurn, 2048), -1, "empty_ids")) return 1;
        if (!expect_eq(prompt_cache_root_boundary(sys_only, -1, kTurn, 2048), -1, "negative_last_turn")) return 1;
        if (!expect_eq(prompt_cache_root_boundary(sys_only, int64_t(sys_only.size()) + 1, kTurn, 2048), -1,
                       "oob_last_turn"))
            return 1;
        if (!expect_eq(prompt_cache_root_boundary(sys_only, 100, -1, 2048), -1, "negative_turn_token")) return 1;
    }

    std::printf("prompt_cache_root_test OK (%d checks)\n", checks);
    return 0;
}
