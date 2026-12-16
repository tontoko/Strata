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
constexpr int64_t kNl = strata::program::kDefaultRoleDelimToken;
constexpr int64_t kNl2 = strata::program::kDefaultRoleDoubleDelimToken;
constexpr int64_t kUser = 846;
constexpr int64_t kAssistant = 74455;
constexpr int64_t kBos = 151643;
constexpr int64_t kBody = 7;

std::vector<int64_t> make_turns(const std::vector<std::pair<int64_t, int64_t>>& role_and_len,
                                int64_t turn_tok = kTurn, int64_t delim_tok = kNl) {
    std::vector<int64_t> ids;
    for (const auto& [role, len] : role_and_len) {
        const std::size_t start = ids.size();
        ids.resize(start + std::size_t(len), kBody);
        ids[start] = turn_tok;
        if (len >= 2) ids[start + 1] = role;
        if (len >= 3 && delim_tok >= 0) ids[start + 2] = delim_tok;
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
    using strata::program::PromptCacheRootConfig;
    using strata::program::build_prompt_checkpoint_cuts;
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
    auto expect_vec = [&](const std::vector<int64_t>& actual, const std::vector<int64_t>& expected,
                          const char* label) -> bool {
        ++checks;
        if (actual != expected) {
            std::fprintf(stderr, "FAIL %s: vector mismatch (got size %zu, expected %zu)\n", label,
                         actual.size(), expected.size());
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

    // 3. Multiple consecutive leading system/developer turns (including \n\n delimiter)
    {
        auto ids = make_turns({{kSystem, 27}, {kSystem, 900}, {kDeveloper, 1500}, {kUser, 80}, {kAssistant, 4}});
        ids[27 + 900 + 2] = kNl2;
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

    // 8. Production build_prompt_checkpoint_cuts tests (replaces synthetic test-local sorting)
    {
        auto ids = make_turns({{kSystem, 13}, {kSystem, 9000}, {kUser, 400}, {kAssistant, 4}});
        const int64_t last_turn = find_last_turn(ids);
        const int64_t root_at = prompt_cache_root_boundary(ids, last_turn, kTurn, 2048);
        if (!expect_eq(root_at, 9013, "req_ckpt0_still_finds_root")) return 1;

        const int64_t turn_at = last_turn;
        const int64_t message_at = message_checkpoint_boundary(ids, 0, turn_at, kTurn, 8192, 16384);
        if (!expect_eq(message_at, 9013, "message_boundary_coexists")) return 1;

        const int64_t prompt_end = int64_t(ids.size()) - 1;
        // Deduplicates root_at == message_at, drops -1s, strictly sorted ascending ending at prompt_end
        const auto cuts_no_pin = build_prompt_checkpoint_cuts(0, root_at, message_at, turn_at, -1, prompt_end);
        if (!expect_vec(cuts_no_pin, {0, 9013, turn_at, prompt_end}, "prod_cuts_no_pin")) return 1;

        // Inserts pin_at in sorted order even when pin_at < root_at
        const auto cuts_with_pin = build_prompt_checkpoint_cuts(0, root_at, message_at, turn_at, 5000, prompt_end);
        if (!expect_vec(cuts_with_pin, {0, 5000, 9013, turn_at, prompt_end}, "prod_cuts_with_pin")) return 1;

        // req_ckpt = 0 (turn_at = -1) still keeps root_at and prompt_end in order
        const auto cuts_ckpt0 = build_prompt_checkpoint_cuts(0, root_at, -1, -1, -1, prompt_end);
        if (!expect_vec(cuts_ckpt0, {0, 9013, prompt_end}, "prod_cuts_ckpt0")) return 1;

        // Out-of-order reread_to > root_at is still strictly sorted (never relies on pin_at >= 0 to sort!)
        const auto cuts_reread_past_root = build_prompt_checkpoint_cuts(9200, root_at, -1, turn_at, -1, prompt_end);
        if (!expect_vec(cuts_reread_past_root, {9013, 9200, turn_at, prompt_end}, "prod_cuts_reread_sorted")) return 1;
    }

    // 9. Explicit BOS prefix and optional leading blank/newline tokens before leading system turns
    {
        auto base = make_turns({{kSystem, 13}, {kSystem, 4262}, {kUser, 36}, {kAssistant, 4}});

        // Explicit BOS prefix is skipped ONLY when configured via PromptCacheRootConfig::bos_token
        std::vector<int64_t> bos_ids = {kBos};
        bos_ids.insert(bos_ids.end(), base.begin(), base.end());
        if (!expect_eq(prompt_cache_root_boundary(bos_ids, find_last_turn(bos_ids), kTurn, 2048), -1,
                       "bos_prefix_not_skipped_without_explicit_config"))
            return 1;
        PromptCacheRootConfig bos_cfg;
        bos_cfg.bos_token = kBos;
        if (!expect_eq(prompt_cache_root_boundary(bos_ids, find_last_turn(bos_ids), kTurn, 2048, bos_cfg), 4276,
                       "explicit_bos_prefix_multi_system"))
            return 1;

        // Arbitrary non-BOS prefix token must NEVER be silently skipped (both default and with bos_cfg)
        constexpr int64_t kNonBosPrefix = 987654;
        std::vector<int64_t> arb_ids = {kNonBosPrefix};
        arb_ids.insert(arb_ids.end(), base.begin(), base.end());
        if (!expect_eq(prompt_cache_root_boundary(arb_ids, find_last_turn(arb_ids), kTurn, 2048), -1,
                       "arbitrary_non_bos_prefix_not_skipped_default"))
            return 1;
        if (!expect_eq(prompt_cache_root_boundary(arb_ids, find_last_turn(arb_ids), kTurn, 2048, bos_cfg), -1,
                       "arbitrary_non_bos_prefix_not_skipped_with_bos_cfg"))
            return 1;

        // Leading blank/newline tokens skipped ONLY when explicitly enabled via allow_leading_delims
        std::vector<int64_t> nl_ids = {kNl, kNl2};
        nl_ids.insert(nl_ids.end(), base.begin(), base.end());
        if (!expect_eq(prompt_cache_root_boundary(nl_ids, find_last_turn(nl_ids), kTurn, 2048), -1,
                       "leading_newlines_not_skipped_by_default"))
            return 1;
        PromptCacheRootConfig nl_cfg;
        nl_cfg.allow_leading_delims = true;
        if (!expect_eq(prompt_cache_root_boundary(nl_ids, find_last_turn(nl_ids), kTurn, 2048, nl_cfg), 4277,
                       "explicit_leading_newlines_multi_system"))
            return 1;

        // Explicit BOS + allow_leading_delims together
        std::vector<int64_t> bos_nl_ids = {kBos, kNl};
        bos_nl_ids.insert(bos_nl_ids.end(), base.begin(), base.end());
        PromptCacheRootConfig bos_nl_cfg;
        bos_nl_cfg.bos_token = kBos;
        bos_nl_cfg.allow_leading_delims = true;
        if (!expect_eq(prompt_cache_root_boundary(bos_nl_ids, find_last_turn(bos_nl_ids), kTurn, 2048, bos_nl_cfg), 4277,
                       "explicit_bos_plus_leading_newline_multi_system"))
            return 1;

        // Explicit BOS before short user turn must NOT advance across user turns
        auto user_base = make_turns({{kUser, 500}, {kUser, 3000}, {kAssistant, 4}});
        std::vector<int64_t> bos_user = {kBos};
        bos_user.insert(bos_user.end(), user_base.begin(), user_base.end());
        if (!expect_eq(prompt_cache_root_boundary(bos_user, find_last_turn(bos_user), kTurn, 2048, bos_cfg), -1,
                       "explicit_bos_prefix_user_not_merged"))
            return 1;
    }

    // 10. In-body special turn token and missing role-header delimiter protection
    {
        // In-body <|im_start|> followed by system WITHOUT \n delimiter at pos 500 (< 2048):
        // must NOT treat it as a valid system header and advance blindly; conservatively stops -> -1.
        auto ids = make_turns({{kSystem, 13}, {kSystem, 4262}, {kUser, 36}, {kAssistant, 4}});
        ids[500] = kTurn;
        ids[501] = kSystem;
        ids[502] = kBody;  // missing \n delimiter
        if (!expect_eq(prompt_cache_root_boundary(ids, find_last_turn(ids), kTurn, 2048), -1,
                       "in_body_turn_system_without_delim_under_threshold"))
            return 1;

        // In-body <|im_start|> followed by arbitrary body token at pos 2600 (>= 2048):
        // conservatively checkpoints at 2600 (strictly inside shared system prompt, never past user turn).
        auto ids2 = make_turns({{kSystem, 13}, {kSystem, 4262}, {kUser, 36}, {kAssistant, 4}});
        ids2[2600] = kTurn;
        ids2[2601] = kBody;
        if (!expect_eq(prompt_cache_root_boundary(ids2, find_last_turn(ids2), kTurn, 2048), 2600,
                       "in_body_turn_ge_threshold_conservative"))
            return 1;

        // Opening turn missing \n delimiter is NOT treated as a leading system header -> falls back to first boundary
        auto no_delim = make_turns({{kSystem, 13}, {kSystem, 4262}, {kUser, 36}, {kAssistant, 4}}, kTurn, -1);
        if (!expect_eq(prompt_cache_root_boundary(no_delim, find_last_turn(no_delim), kTurn, 2048), -1,
                       "missing_header_delim_not_merged"))
            return 1;
    }

    // 11. Decoupling from --tail-role-token & custom tokenizer config (supports both system & developer independently)
    {
        constexpr int64_t kCustomTurn = 50000;
        constexpr int64_t kCustomSys = 777;
        constexpr int64_t kCustomDev = 778;
        constexpr int64_t kCustomTailEffort = 999;  // completely distinct tail_role_token!
        constexpr int64_t kCustomUser = 888;
        constexpr int64_t kCustomDelim = 10;

        auto custom_ids = make_turns(
            {{kCustomSys, 20}, {kCustomDev, 3000}, {kCustomUser, 40}, {kCustomTailEffort, 12}, {kCustomUser, 4}},
            kCustomTurn, kCustomDelim);
        // Simulate tail_role_token moving last_turn before the trailing effort turn (independent of root_role_tokens)
        const int64_t last_turn = 20 + 3000 + 40;

        // Without custom config, unknown tokenizer falls back to first boundary (20 < 2048 -> -1)
        if (!expect_eq(prompt_cache_root_boundary(custom_ids, last_turn, kCustomTurn, 2048), -1,
                       "custom_tokenizer_unknown_role_fallback"))
            return 1;

        // With dedicated leading_role_tokens {kCustomSys, kCustomDev} (distinct from kCustomTailEffort!)
        PromptCacheRootConfig cfg;
        cfg.leading_role_tokens = {kCustomSys, kCustomDev};
        cfg.role_delim_tokens = {kCustomDelim};
        if (!expect_eq(prompt_cache_root_boundary(custom_ids, last_turn, kCustomTurn, 2048, cfg), 3020,
                       "custom_tokenizer_dedicated_root_roles_decoupled_from_tail"))
            return 1;

        // Custom tokenizer with check_role_delim = false works without a delimiter token
        auto custom_nodelim = make_turns({{kCustomSys, 20}, {kCustomDev, 3000}, {kCustomUser, 40}, {kCustomUser, 4}},
                                         kCustomTurn, -1);
        PromptCacheRootConfig cfg_nodelim;
        cfg_nodelim.leading_role_tokens = {kCustomSys, kCustomDev};
        cfg_nodelim.check_role_delim = false;
        if (!expect_eq(prompt_cache_root_boundary(custom_nodelim, find_last_turn(custom_nodelim, kCustomTurn),
                                                  kCustomTurn, 2048, cfg_nodelim),
                       3020, "custom_tokenizer_no_delim_option"))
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

    // 12. System-only prompt up to last_turn (no user turn before assistant) & degenerate inputs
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
