#include "park_sim.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "graph_data.hpp"

namespace park {

namespace detail {

namespace gd = graph_data;

class Rng {
public:
    explicit Rng(uint64_t seed) : gen_(seed) {}

    double normal(double mean, double stddev) {
        return std::normal_distribution<double>(mean, stddev)(gen_);
    }

    double uniform01() { return std::uniform_real_distribution<double>(0.0, 1.0)(gen_); }

    int randint(int lo_inclusive, int hi_exclusive) {
        return std::uniform_int_distribution<int>(lo_inclusive, hi_exclusive - 1)(gen_);
    }

    double lognormal(double mu, double sigma) {
        return std::lognormal_distribution<double>(mu, sigma)(gen_);
    }

    std::mt19937_64& engine() { return gen_; }

private:
    std::mt19937_64 gen_;
};

struct Ride {
    RideStatus status = RideStatus::Open;
    int broken_until = 0;
    int generation = 0;
    double next_board_sec = 0.0;
    double current_wait = 0.0;
    int incoming = 0;
    std::unordered_map<int, int> pending_board;
    std::vector<int> on_ride;
    std::vector<int> evacuation;
    std::vector<int> evacuating_on_ride;
    bool evacuation_active = false;
};

class TimingWheel {
public:
    TimingWheel() : buckets_(kSimHorizonSec + 1) {}

    void schedule(int at_second, Event event) {
        if (at_second < current_sec_) {
            at_second = current_sec_;
        }
        if (at_second > kSimHorizonSec) {
            at_second = kSimHorizonSec;
        }
        buckets_[at_second].push_back(event);
        if (at_second > max_scheduled_) {
            max_scheduled_ = at_second;
        }
    }

    bool empty() const {
        if (max_scheduled_ < 0) {
            return true;
        }
        advance_cursor();
        return cursor_ > max_scheduled_;
    }

    std::pair<int, std::vector<Event>> pop_next() {
        advance_cursor();
        if (cursor_ > max_scheduled_) {
            return {current_sec_, {}};
        }
        current_sec_ = cursor_;
        auto events = std::move(buckets_[cursor_]);
        buckets_[cursor_] = {};
        const int sec = cursor_;
        ++cursor_;
        return {sec, events};
    }

private:
    void advance_cursor() const {
        while (cursor_ <= max_scheduled_ && buckets_[cursor_].empty()) {
            ++cursor_;
        }
    }

    mutable int cursor_ = 0;
    mutable int max_scheduled_ = -1;
    int current_sec_ = 0;
    std::vector<std::vector<Event>> buckets_;
};

struct PartyArrays {
    int count = 0;
    std::vector<int32_t> party_size;
    std::vector<int32_t> spawn_sec;
    std::vector<int32_t> leave_sec;
    std::vector<int32_t> location_node_idx;
    std::vector<float> effective_speed;
    std::vector<int8_t> state;
    std::vector<int32_t> target_ride_id;
    std::vector<int32_t> target_node_idx;
    std::vector<int32_t> walk_target_ride;
    std::vector<std::array<int16_t, kNumRides>> preference_order;
    std::vector<std::array<float, kNumRides>> balk_sec;
    std::vector<std::array<float, kNumRides>> preferences;
    std::vector<std::array<uint8_t, kNumRides>> must_do_remaining;
    std::vector<std::array<int16_t, kNumRides>> ride_history;
    std::vector<int32_t> rides_completed;
};

int party_walk_sec(int from_idx, int to_idx, float speed) {
    const int base = gd::kBaseWalkMatrix[from_idx][to_idx];
    const double scale = kBaseWalkingSpeed / std::max(0.1f, speed);
    return std::max(1, static_cast<int>(std::ceil(base * scale)));
}

int party_walk_to_ride_sec(int from_idx, int ride_id, float speed) {
    const int base = gd::kBaseWalkToRides[from_idx][ride_id];
    const double scale = kBaseWalkingSpeed / std::max(0.1f, speed);
    return std::max(1, static_cast<int>(std::ceil(base * scale)));
}

int sample_walk_variant(Rng& rng, int from_idx, int to_idx) {
    if (!gd::kWalkPathRandom || from_idx == to_idx) {
        return 0;
    }
    const int n = static_cast<int>(gd::kWalkVariantCount[from_idx][to_idx]);
    if (n <= 1) {
        return 0;
    }
    const double tau = gd::kWalkPathSoftmaxTauSec;
    const int shortest = gd::kWalkVariantBaseSec[from_idx][to_idx][0];
    double weights[gd::kWalkPathMaxVariants];
    double total = 0.0;
    for (int k = 0; k < n; ++k) {
        const int sec = gd::kWalkVariantBaseSec[from_idx][to_idx][k];
        const double w = (tau <= 1e-9) ? (k == 0 ? 1.0 : 0.0)
                                      : std::exp(-(static_cast<double>(sec - shortest)) / tau);
        weights[k] = w;
        total += w;
    }
    if (total <= 0.0) {
        return 0;
    }
    double r = rng.uniform01() * total;
    for (int k = 0; k < n; ++k) {
        r -= weights[k];
        if (r <= 0.0) {
            return k;
        }
    }
    return n - 1;
}

int party_walk_sec_variant(int from_idx, int to_idx, float speed, int variant) {
    const int n = static_cast<int>(gd::kWalkVariantCount[from_idx][to_idx]);
    const int k = std::max(0, std::min(variant, std::max(0, n - 1)));
    const int base = (n > 0) ? gd::kWalkVariantBaseSec[from_idx][to_idx][k]
                             : gd::kBaseWalkMatrix[from_idx][to_idx];
    const double scale = kBaseWalkingSpeed / std::max(0.1f, speed);
    return std::max(1, static_cast<int>(std::ceil(base * scale)));
}

void compute_preference_order(
    const std::array<float, kNumRides>& prefs,
    const std::array<uint8_t, kNumRides>& must_do,
    std::array<int16_t, kNumRides>& order) {
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        const bool must_a = must_do[a] != 0;
        const bool must_b = must_do[b] != 0;
        if (must_a != must_b) {
            return must_a > must_b;
        }
        if (prefs[a] != prefs[b]) {
            return prefs[a] > prefs[b];
        }
        return a < b;
    });
}

void compute_balk_sec(const std::array<float, kNumRides>& prefs, std::array<float, kNumRides>& out) {
    for (int i = 0; i < kNumRides; ++i) {
        out[i] = static_cast<float>(kBaseBalkSec + kBalkScale * std::pow(prefs[i], kBalkPrefExp));
    }
}

float party_effective_speed(Rng& rng, int party_size) {
    float min_speed = std::numeric_limits<float>::max();
    for (int i = 0; i < party_size; ++i) {
        min_speed = std::min(min_speed, static_cast<float>(rng.lognormal(kMemberSpeedLogMu, kMemberSpeedLogSigma)));
    }
    return min_speed;
}

int random_idle_node_idx(Rng& rng, int from_idx) {
    const auto& candidates = gd::kIdleNeighborNodeIdx[from_idx];
    if (candidates.empty()) {
        return from_idx;
    }
    return candidates[rng.randint(0, static_cast<int>(candidates.size()))];
}

bool route_candidate_feasible(
    int ride_id,
    int current_ride,
    int node_idx,
    double scale,
    int remaining,
    const std::array<bool, kNumRides>& open_mask,
    const std::array<float, kNumRides>& wait_times,
    const std::array<int, kNumRides>& durations) {
    if (current_ride >= 0 && ride_id == current_ride) {
        return false;
    }
    if (!open_mask[ride_id]) {
        return false;
    }
    const int walk = std::max(1, static_cast<int>(std::ceil(gd::kBaseWalkToRides[node_idx][ride_id] * scale)));
    return walk + static_cast<int>(wait_times[ride_id]) + durations[ride_id] <= remaining;
}

int max_repeats_for_pref(float preference) {
    const int scaled =
        1 + static_cast<int>(std::floor(kRepeatPrefScale * static_cast<double>(preference) * kNumRides));
    return std::max(1, std::min(scaled, kRepeatMax));
}

int route_one(
    int party_id,
    int now_sec,
    const PartyArrays& parties,
    const std::array<bool, kNumRides>& open_mask,
    const std::array<float, kNumRides>& wait_times,
    const std::array<int, kNumRides>& durations,
    double rand_u01) {
    // Soft park close: no new rides after official close; finish queue/ride then leave.
    if (now_sec >= kDaySeconds || now_sec >= parties.leave_sec[party_id]) {
        return kExitRideId;
    }

    // Parties staying until close may finish a queued/on-ride experience after close.
    int remaining = parties.leave_sec[party_id] - now_sec;
    if (parties.leave_sec[party_id] >= kDaySeconds) {
        remaining = kDaySeconds + kCloseDrainSec - now_sec;
    }
    const int node_idx = parties.location_node_idx[party_id];
    float speed = parties.effective_speed[party_id];
    if (speed < 0.1f) {
        speed = 0.1f;
    }
    const double scale = kBaseWalkingSpeed / speed;
    const int current_ride = gd::kNodeIdxToRide[node_idx];
    const auto& order = parties.preference_order[party_id];
    const auto& history = parties.ride_history[party_id];
    const auto& prefs = parties.preferences[party_id];
    const auto& balk = parties.balk_sec[party_id];

    auto feasible = [&](int ride_id) {
        return route_candidate_feasible(
            ride_id, current_ride, node_idx, scale, remaining, open_mask, wait_times, durations);
    };

    // Pass 1 — fresh rides (never completed by this party).
    for (int k = 0; k < kNumRides; ++k) {
        const int ride_id = order[k];
        if (history[ride_id] != 0) {
            continue;
        }
        if (!feasible(ride_id)) {
            continue;
        }
        if (wait_times[ride_id] <= balk[ride_id]) {
            return ride_id;
        }
    }

    // Pass 2 — preferred / limited repeats.
    for (int k = 0; k < kNumRides; ++k) {
        const int ride_id = order[k];
        const int hist = history[ride_id];
        if (hist < 1) {
            continue;
        }
        const bool top_k = k < kRepeatTopK;
        const bool high_pref = prefs[ride_id] >= static_cast<float>(kRepeatPrefThreshold);
        if (!top_k && !high_pref) {
            continue;
        }
        if (hist >= max_repeats_for_pref(prefs[ride_id])) {
            continue;
        }
        if (!feasible(ride_id)) {
            continue;
        }
        const float effective_balk = balk[ride_id] * static_cast<float>(kRepeatBalkFactor);
        if (wait_times[ride_id] <= effective_balk) {
            return ride_id;
        }
    }

    // Pass 3 — opportunistic short wait (any history).
    float min_feasible_wait = std::numeric_limits<float>::infinity();
    for (int k = 0; k < kNumRides; ++k) {
        const int ride_id = order[k];
        if (!feasible(ride_id)) {
            continue;
        }
        min_feasible_wait = std::min(min_feasible_wait, wait_times[ride_id]);
    }
    if (std::isfinite(min_feasible_wait)) {
        int best_ride = -1;
        int best_hist = std::numeric_limits<int>::max();
        int best_rank = std::numeric_limits<int>::max();
        for (int k = 0; k < kNumRides; ++k) {
            const int ride_id = order[k];
            if (!feasible(ride_id)) {
                continue;
            }
            const float wait = wait_times[ride_id];
            const bool absolute_short = wait <= static_cast<float>(kShortWaitSec);
            const bool relative_short = min_feasible_wait <= static_cast<float>(kShortWaitSec) &&
                                        wait <= min_feasible_wait + static_cast<float>(kShortWaitSlackSec);
            if (!absolute_short && !relative_short) {
                continue;
            }
            const int hist = history[ride_id];
            if (hist < best_hist || (hist == best_hist && k < best_rank)) {
                best_ride = ride_id;
                best_hist = hist;
                best_rank = k;
            }
        }
        if (best_ride >= 0) {
            return best_ride;
        }
    }

    // Pass 4 — idle wander or novelty-aware force-pick.
    if (rand_u01 < kIdleWalkProb) {
        return kRouteIdleCode;
    }

    int best_ride = -1;
    int best_hist = std::numeric_limits<int>::max();
    for (int k = 0; k < kNumRides; ++k) {
        const int ride_id = order[k];
        if (!feasible(ride_id)) {
            continue;
        }
        const int hist = history[ride_id];
        if (hist < best_hist) {
            best_ride = ride_id;
            best_hist = hist;
            if (best_hist == 0) {
                break;  // preference order already; first fresh feasible wins
            }
        }
    }
    if (best_ride >= 0) {
        return best_ride;
    }

    return kExitRideId;
}

void route_batch(
    const std::vector<int32_t>& party_ids,
    int now_sec,
    PartyArrays& parties,
    const std::array<bool, kNumRides>& open_mask,
    const std::array<float, kNumRides>& wait_times,
    const std::array<int, kNumRides>& durations,
    Rng& rng,
    const std::function<void(int, int)>& assign_route) {
    for (size_t start = 0; start < party_ids.size(); start += kMaxRouteBatch) {
        const size_t end = std::min(party_ids.size(), start + kMaxRouteBatch);
        for (size_t i = start; i < end; ++i) {
            const int pid = party_ids[i];
            const int target = route_one(pid, now_sec, parties, open_mask, wait_times, durations, rng.uniform01());
            assign_route(pid, target);
        }
    }
}

class Simulator {
public:
    explicit Simulator(uint64_t seed) : rng_(seed) {
        for (int i = 0; i < kNumRides; ++i) {
            rides_[i].status = RideStatus::Open;
        }
    }

    DayMetricsResult run(bool randomize_prefs = false) {
        const auto t0 = std::chrono::steady_clock::now();
        reset();
        spawn_day(randomize_prefs);
        metrics_.total_parties = parties_.count;
        metrics_.total_guests = total_guests_;
        metrics_.must_dos_assigned = must_dos_assigned_at_spawn_;

        for (const auto& [spawn_sec, party_id] : spawn_schedule_) {
            wheel_.schedule(spawn_sec, Event{EventType::PartySpawn, party_id, -1, 0});
        }

        run_event_loop();

        finalize_recording();

        const auto t1 = std::chrono::steady_clock::now();
        metrics_.wall_time_sec =
            std::chrono::duration<double>(t1 - t0).count();
        if (recording_ != nullptr) {
            recording_->metrics = metrics_;
        }
        return metrics_;
    }

    DayMetricsResult run_focal(const FocalPartyConfig& focal) {
        const auto t0 = std::chrono::steady_clock::now();
        hold_routing_ = false;
        hybrid_crowd_heuristic_ = false;
        soft_human_leave_ = false;
        play_mode_ = true;
        reset();
        spawn_day(/*randomize_prefs=*/false);
        override_focal_party(focal);
        metrics_.total_parties = parties_.count;
        metrics_.total_guests = total_guests_;
        metrics_.must_dos_assigned = must_dos_assigned_at_spawn_;

        for (const auto& [spawn_sec, party_id] : spawn_schedule_) {
            wheel_.schedule(spawn_sec, Event{EventType::PartySpawn, party_id, -1, 0});
        }

        run_event_loop();

        finalize_recording();
        if (focal_party_id_ >= 0 && focal_party_id_ < parties_.count) {
            focal_stats_.rides_completed = parties_.rides_completed[focal_party_id_];
            focal_stats_.exited =
                parties_.state[focal_party_id_] == static_cast<int8_t>(PartyState::Exited) ? 1 : 0;
        }

        const auto t1 = std::chrono::steady_clock::now();
        metrics_.wall_time_sec =
            std::chrono::duration<double>(t1 - t0).count();
        if (recording_ != nullptr) {
            recording_->metrics = metrics_;
        }
        return metrics_;
    }

    void run_event_loop() {
        while (!wheel_.empty()) {
            auto [now_sec, events] = wheel_.pop_next();
            if (now_sec > kSimHorizonSec) {
                break;
            }

            update_wait_estimates(now_sec);
            maybe_sample(now_sec);
            maybe_record_ride_sample(now_sec);

            if (now_sec < kDaySeconds) {
                for (int ride_id = 0; ride_id < kNumRides; ++ride_id) {
                    auto route_now = maybe_breakdown(ride_id, now_sec);
                    if (route_now.has_value()) {
                        metrics_.breakdown_count += 1;
                        on_breakdown(ride_id, *route_now, now_sec);
                    }
                }
            }

            std::vector<int32_t> deciding;
            deciding.reserve(events.size());

            for (const auto& event : events) {
                switch (event.type) {
                    case EventType::PartySpawn:
                        parties_.location_node_idx[event.party_id] = gd::kEntranceNodeIdx;
                        deciding.push_back(event.party_id);
                        break;
                    case EventType::ArriveAtDestination:
                        append_deciding(handle_arrive(event.party_id, now_sec), deciding);
                        break;
                    case EventType::RideStart:
                        handle_ride_start(event, now_sec);
                        break;
                    case EventType::RideComplete:
                        deciding.push_back(event.party_id);
                        handle_ride_complete(event.party_id, event.ride_id, now_sec);
                        break;
                    case EventType::BreakdownEnd:
                        on_breakdown_end(event.ride_id, event.ride_generation, now_sec);
                        break;
                    case EventType::EvacuateParty:
                        append_deciding(handle_evacuate(event, now_sec), deciding);
                        break;
                }
            }

            if (!deciding.empty()) {
                route_parties(deciding, now_sec);
            }
        }
    }

    PlayStepResult play_advance_step() {
        PlayStepResult result{};
        result.focal_party_id = focal_party_id_;
        constexpr int kMaxPpoBatch = 256;

        while (true) {
            if (!env_ensure_routing_ready()) {
                finalize_recording();
                result.done = true;
                result.metrics = env_finalize();
                result.focal = env_focal_stats();
                result.now_sec = env_now_sec_;
                if (recording_ != nullptr) {
                    recording_->metrics = metrics_;
                }
                return result;
            }

            result.now_sec = env_now_sec_;
            result.focal = env_focal_stats();
            const auto pending = env_pending_party_ids();
            if (pending.empty()) {
                continue;
            }

            // Heuristic crowd: only focal is queued.
            if (hybrid_crowd_heuristic_) {
                if (focal_policy_ == 1) {
                    env_apply_heuristic_for_current();
                    continue;
                }
                if (focal_policy_ == 2) {
                    result.needs_ppo_batch = true;
                    result.n_ppo = 1;
                    result.ppo_party_ids = {pending.front()};
                    const auto flat = env_build_obs(pending.front()).flat();
                    result.ppo_obs.assign(flat.begin(), flat.end());
                    return result;
                }
                // human
                result.needs_human = true;
                result.human_obs = env_build_obs(env_current_party());
                return result;
            }

            // PPO crowd (full hold): emit non-focal prefix as PPO batch; handle focal specially.
            std::vector<int32_t> ppo_ids;
            ppo_ids.reserve(std::min(static_cast<size_t>(kMaxPpoBatch), pending.size()));
            for (int pid : pending) {
                if (static_cast<int>(ppo_ids.size()) >= kMaxPpoBatch) {
                    break;
                }
                if (pid == focal_party_id_) {
                    if (focal_policy_ == 2) {
                        ppo_ids.push_back(pid);
                    }
                    break;
                }
                ppo_ids.push_back(pid);
            }

            if (!ppo_ids.empty()) {
                result.needs_ppo_batch = true;
                result.n_ppo = static_cast<int>(ppo_ids.size());
                result.ppo_party_ids = ppo_ids;
                result.ppo_obs.reserve(static_cast<size_t>(result.n_ppo) * kFlatObsDim);
                for (int pid : ppo_ids) {
                    const auto flat = env_build_obs(pid).flat();
                    result.ppo_obs.insert(result.ppo_obs.end(), flat.begin(), flat.end());
                }
                return result;
            }

            // Focal at front of queue, not included in PPO batch above.
            if (focal_policy_ == 1) {
                env_apply_heuristic_for_current();
                continue;
            }
            if (focal_policy_ == 2) {
                result.needs_ppo_batch = true;
                result.n_ppo = 1;
                result.ppo_party_ids = {pending.front()};
                const auto flat = env_build_obs(pending.front()).flat();
                result.ppo_obs.assign(flat.begin(), flat.end());
                return result;
            }
            result.needs_human = true;
            result.human_obs = env_build_obs(env_current_party());
            return result;
        }
    }

    void set_bc_recorder(std::vector<BCSample>* out) { bc_out_ = out; }

    void set_recording(DayRecording* out, int sample_interval_sec = 60) {
        recording_ = out;
        viz_sample_interval_sec_ = std::max(1, sample_interval_sec);
        next_viz_sample_sec_ = 0;
    }

    void override_focal_party(const FocalPartyConfig& cfg) {
        if (parties_.count <= 0) {
            return;
        }
        focal_party_id_ = 0;
        is_focal_.assign(static_cast<size_t>(parties_.count), 0);
        is_focal_[0] = 1;
        const int old_size = parties_.party_size[0];
        int old_must_assigned = 0;
        for (int i = 0; i < kNumRides; ++i) {
            old_must_assigned += parties_.must_do_remaining[0][i];
        }
        total_guests_ = total_guests_ - old_size + 1;
        parties_.party_size[0] = 1;
        parties_.spawn_sec[0] = std::clamp(cfg.spawn_sec, 0, kDaySeconds - kMinDwellSec);
        parties_.leave_sec[0] =
            std::clamp(cfg.leave_sec, parties_.spawn_sec[0] + kMinDwellSec, kDaySeconds);
        // Deterministic size-1 speed (avoid consuming RNG after spawn_day).
        parties_.effective_speed[0] = static_cast<float>(kBaseWalkingSpeed);
        parties_.location_node_idx[0] = gd::kEntranceNodeIdx;
        parties_.state[0] = static_cast<int8_t>(PartyState::Walking);
        parties_.target_ride_id[0] = kRouteIdleCode;
        parties_.target_node_idx[0] = gd::kEntranceNodeIdx;
        parties_.walk_target_ride[0] = -1;
        parties_.ride_history[0] = {};
        parties_.rides_completed[0] = 0;

        std::array<float, kNumRides> prefs{};
        std::array<uint8_t, kNumRides> must_do{};
        float sum = 0.0f;
        int must_assigned = 0;
        for (int i = 0; i < kNumRides; ++i) {
            must_do[i] = cfg.must_dos[i] ? 1 : 0;
            if (must_do[i]) {
                ++must_assigned;
            }
            float w = std::max(0.0f, cfg.preference_weights[i]);
            if (must_do[i]) {
                w *= static_cast<float>(kMustDoPrefBoost);
            }
            prefs[i] = w;
            sum += w;
        }
        if (sum <= 0.0f) {
            for (int i = 0; i < kNumRides; ++i) {
                prefs[i] = 1.0f;
            }
            sum = static_cast<float>(kNumRides);
        }
        for (int i = 0; i < kNumRides; ++i) {
            prefs[i] /= sum;
        }
        parties_.preferences[0] = prefs;
        parties_.must_do_remaining[0] = must_do;
        compute_preference_order(prefs, must_do, parties_.preference_order[0]);
        compute_balk_sec(prefs, parties_.balk_sec[0]);
        must_dos_assigned_at_spawn_ += static_cast<int64_t>(must_assigned - old_must_assigned);

        spawn_schedule_.erase(
            std::remove_if(
                spawn_schedule_.begin(),
                spawn_schedule_.end(),
                [](const std::pair<int, int>& p) { return p.second == 0; }),
            spawn_schedule_.end());
        spawn_schedule_.emplace_back(parties_.spawn_sec[0], 0);

        focal_stats_ = FocalPartyStats{};
        focal_stats_.party_id = 0;
        focal_stats_.spawn_sec = parties_.spawn_sec[0];
        focal_stats_.leave_sec = parties_.leave_sec[0];
        focal_stats_.must_dos_assigned = must_assigned;
        focal_stats_.preferences = prefs;
        focal_stats_.must_dos_initial = must_do;
        focal_top3_ = {};
        for (int k = 0; k < 3 && k < kNumRides; ++k) {
            focal_top3_[static_cast<size_t>(k)] = parties_.preference_order[0][k];
        }
    }

    /** Update focal prefs/must-dos without resetting location, history, or clock. */
    void update_focal_preferences(const FocalPartyConfig& cfg) {
        if (focal_party_id_ < 0 || parties_.count <= 0) {
            return;
        }
        const int pid = focal_party_id_;
        std::array<float, kNumRides> prefs{};
        std::array<uint8_t, kNumRides> must_do{};
        float sum = 0.0f;
        int must_assigned = 0;
        for (int i = 0; i < kNumRides; ++i) {
            must_do[i] = cfg.must_dos[i] ? 1 : 0;
            if (must_do[i]) {
                ++must_assigned;
            }
            float w = std::max(0.0f, cfg.preference_weights[i]);
            if (must_do[i]) {
                w *= static_cast<float>(kMustDoPrefBoost);
            }
            prefs[i] = w;
            sum += w;
        }
        if (sum <= 0.0f) {
            for (int i = 0; i < kNumRides; ++i) {
                prefs[i] = 1.0f;
            }
            sum = static_cast<float>(kNumRides);
        }
        for (int i = 0; i < kNumRides; ++i) {
            prefs[i] /= sum;
        }

        // Remaining must-dos: UI flags that have not yet been completed this day.
        std::array<uint8_t, kNumRides> must_remaining{};
        for (int i = 0; i < kNumRides; ++i) {
            must_remaining[i] =
                (must_do[i] && parties_.ride_history[pid][i] == 0) ? 1 : 0;
        }

        parties_.preferences[pid] = prefs;
        parties_.must_do_remaining[pid] = must_remaining;
        compute_preference_order(prefs, must_remaining, parties_.preference_order[pid]);
        compute_balk_sec(prefs, parties_.balk_sec[pid]);

        focal_stats_.must_dos_assigned = must_assigned;
        focal_stats_.preferences = prefs;
        focal_stats_.must_dos_initial = must_do;
        focal_top3_ = {};
        for (int k = 0; k < 3 && k < kNumRides; ++k) {
            focal_top3_[static_cast<size_t>(k)] = parties_.preference_order[pid][k];
        }
    }

    int env_focal_state() const {
        if (focal_party_id_ < 0 || focal_party_id_ >= parties_.count) {
            return 0;
        }
        return static_cast<int>(parties_.state[focal_party_id_]);
    }

    std::array<int16_t, kNumRides> env_focal_ride_history() const {
        std::array<int16_t, kNumRides> out{};
        if (focal_party_id_ >= 0 && focal_party_id_ < parties_.count) {
            out = parties_.ride_history[focal_party_id_];
        }
        return out;
    }

    void env_begin(uint64_t seed) {
        hold_routing_ = true;
        hybrid_crowd_heuristic_ = false;
        soft_human_leave_ = false;
        play_mode_ = false;
        personal_mode_ = false;
        focal_party_id_ = -1;
        env_done_ = false;
        env_now_sec_ = 0;
        env_queue_.clear();
        env_queue_pos_ = 0;
        rng_ = Rng(seed);
        reset();
        // Default ParkEnv.reset matches play/watch/visualize (popularity-weighted).
        // Personal PPO / BC pass randomize_prefs=true explicitly.
        spawn_day(/*randomize_prefs=*/false);
        is_focal_.assign(static_cast<size_t>(parties_.count), 0);
        pending_pref_reward_.assign(static_cast<size_t>(parties_.count), 0.0f);
        metrics_.total_parties = parties_.count;
        metrics_.total_guests = total_guests_;
        metrics_.must_dos_assigned = must_dos_assigned_at_spawn_;
        for (const auto& [spawn_sec, party_id] : spawn_schedule_) {
            wheel_.schedule(spawn_sec, Event{EventType::PartySpawn, party_id, -1, 0});
        }
    }

    void env_begin_personal(uint64_t seed, int n_focals) {
        hold_routing_ = true;
        hybrid_crowd_heuristic_ = true;
        soft_human_leave_ = false;
        play_mode_ = false;
        personal_mode_ = true;
        focal_party_id_ = -1;
        env_done_ = false;
        env_now_sec_ = 0;
        env_queue_.clear();
        env_queue_pos_ = 0;
        rng_ = Rng(seed);
        reset();
        spawn_day(/*randomize_prefs=*/true);
        // Flags cleared by reset(); restore personal hybrid mode.
        hold_routing_ = true;
        hybrid_crowd_heuristic_ = true;
        personal_mode_ = true;
        select_personal_focals(n_focals);
        pending_pref_reward_.assign(static_cast<size_t>(parties_.count), 0.0f);
        metrics_.total_parties = parties_.count;
        metrics_.total_guests = total_guests_;
        metrics_.must_dos_assigned = must_dos_assigned_at_spawn_;
        personal_stats_ = PersonalDayStats{};
        personal_stats_.n_focals = 0;
        for (int pid = 0; pid < parties_.count; ++pid) {
            if (!is_focal_party(pid)) {
                continue;
            }
            personal_stats_.n_focals += 1;
            for (int r = 0; r < kNumRides; ++r) {
                personal_stats_.must_dos_assigned += parties_.must_do_remaining[pid][r];
            }
        }
        for (const auto& [spawn_sec, party_id] : spawn_schedule_) {
            wheel_.schedule(spawn_sec, Event{EventType::PartySpawn, party_id, -1, 0});
        }
    }

    bool is_focal_party(int party_id) const {
        return party_id >= 0 && static_cast<size_t>(party_id) < is_focal_.size() &&
               is_focal_[static_cast<size_t>(party_id)] != 0;
    }

    void select_personal_focals(int n_focals) {
        is_focal_.assign(static_cast<size_t>(parties_.count), 0);
        if (parties_.count <= 0 || n_focals <= 0) {
            return;
        }
        const int n = std::min(n_focals, parties_.count);
        // Spread focals evenly across the spawn schedule for diverse park times.
        std::vector<int> order(static_cast<size_t>(parties_.count));
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return parties_.spawn_sec[a] < parties_.spawn_sec[b];
        });
        for (int i = 0; i < n; ++i) {
            const size_t idx = static_cast<size_t>(i) * order.size() / static_cast<size_t>(n);
            const int pid = order[idx];
            mark_party_as_focal(pid);
        }
    }

    void mark_party_as_focal(int pid) {
        if (pid < 0 || pid >= parties_.count) {
            return;
        }
        if (static_cast<size_t>(pid) >= is_focal_.size()) {
            is_focal_.resize(static_cast<size_t>(parties_.count), 0);
        }
        if (is_focal_[static_cast<size_t>(pid)] != 0) {
            return;
        }
        const int old_size = parties_.party_size[pid];
        total_guests_ = total_guests_ - old_size + 1;
        parties_.party_size[pid] = 1;
        parties_.effective_speed[pid] = static_cast<float>(kBaseWalkingSpeed);
        is_focal_[static_cast<size_t>(pid)] = 1;
    }

    void env_begin_play(
        uint64_t seed,
        const FocalPartyConfig& focal,
        bool crowd_auto_heuristic,
        int focal_policy,
        bool soft_human_leave,
        bool enable_recording,
        int sample_interval_sec) {
        hold_routing_ = true;
        env_done_ = false;
        env_now_sec_ = 0;
        env_queue_.clear();
        env_queue_pos_ = 0;
        rng_ = Rng(seed);
        reset();
        spawn_day(/*randomize_prefs=*/false);
        override_focal_party(focal);
        // Flags must be set after reset() which clears hybrid/play state.
        hold_routing_ = true;
        hybrid_crowd_heuristic_ = crowd_auto_heuristic;
        soft_human_leave_ = soft_human_leave;
        play_mode_ = true;
        personal_mode_ = false;
        focal_policy_ = focal_policy;
        pending_pref_reward_.assign(static_cast<size_t>(parties_.count), 0.0f);
        metrics_.total_parties = parties_.count;
        metrics_.total_guests = total_guests_;
        metrics_.must_dos_assigned = must_dos_assigned_at_spawn_;
        if (enable_recording) {
            owned_recording_ = DayRecording{};
            set_recording(&owned_recording_, sample_interval_sec);
        } else {
            recording_ = nullptr;
        }
        for (const auto& [spawn_sec, party_id] : spawn_schedule_) {
            wheel_.schedule(spawn_sec, Event{EventType::PartySpawn, party_id, -1, 0});
        }
    }

    bool env_pump() {
        while (env_queue_pos_ >= env_queue_.size()) {
            env_queue_.clear();
            env_queue_pos_ = 0;
            if (env_done_ || wheel_.empty()) {
                env_done_ = true;
                return false;
            }
            if (!env_tick()) {
                env_done_ = true;
                return false;
            }
        }
        return true;
    }

    int env_current_party() const {
        return env_queue_[env_queue_pos_];
    }

    int env_now_sec() const { return env_now_sec_; }

    Observation env_build_obs(int party_id) const {
        return build_observation(party_id, env_now_sec_);
    }

    void env_apply_action(int action) {
        const int party_id = env_current_party();
        int target = target_from_action(action);
        if (env_now_sec_ >= kDaySeconds) {
            target = kExitRideId;
        } else if (!(soft_human_leave_ && party_id == focal_party_id_) &&
                   env_now_sec_ >= parties_.leave_sec[party_id]) {
            target = kExitRideId;
        }
        assign_route(party_id, target, env_now_sec_);
        ++env_queue_pos_;
    }

    void env_apply_heuristic_for_current() {
        const int party_id = env_current_party();
        const int target = route_one(
            party_id,
            env_now_sec_,
            parties_,
            open_mask_,
            wait_arr_,
            duration_arr_,
            rng_.uniform01());
        assign_route(party_id, target, env_now_sec_);
        ++env_queue_pos_;
    }

    std::vector<int32_t> env_pending_party_ids() const {
        std::vector<int32_t> out;
        if (env_queue_pos_ >= env_queue_.size()) {
            return out;
        }
        out.assign(env_queue_.begin() + static_cast<std::ptrdiff_t>(env_queue_pos_), env_queue_.end());
        return out;
    }

    FocalPartyStats env_focal_stats() const {
        FocalPartyStats out = focal_stats_;
        if (focal_party_id_ >= 0 && focal_party_id_ < parties_.count) {
            out.rides_completed = parties_.rides_completed[focal_party_id_];
            out.exited =
                parties_.state[focal_party_id_] == static_cast<int8_t>(PartyState::Exited) ? 1 : 0;
        }
        return out;
    }

    const DayRecording& env_owned_recording() const { return owned_recording_; }

    DayRecording* mutable_owned_recording() { return &owned_recording_; }

    double current_wait_variance() const {
        double mean = 0.0;
        int valid = 0;
        for (int r = 0; r < kNumRides; ++r) {
            if (wait_arr_[r] < 9000.0f) {
                mean += wait_arr_[r];
                ++valid;
            }
        }
        if (valid <= 0) {
            return 0.0;
        }
        mean /= valid;
        double var = 0.0;
        for (int r = 0; r < kNumRides; ++r) {
            if (wait_arr_[r] < 9000.0f) {
                const double d = wait_arr_[r] - mean;
                var += d * d;
            }
        }
        return var / valid;
    }

    static float pref_value(float pref) {
        const float p = std::max(0.0f, pref);
        if (kPrefRewardExp == 1.0f) {
            return p;
        }
        return std::pow(p, kPrefRewardExp);
    }

    float remaining_pref_mass(int party_id) const {
        // Sharpened unfinished pref mass (matches completion bonus / urgency).
        float mass = 0.0f;
        for (int r = 0; r < kNumRides; ++r) {
            if (parties_.ride_history[party_id][r] == 0) {
                mass += pref_value(parties_.preferences[party_id][static_cast<size_t>(r)]);
            }
        }
        return mass;
    }

    int remaining_must_do_count(int party_id) const {
        int count = 0;
        for (int r = 0; r < kNumRides; ++r) {
            count += parties_.must_do_remaining[party_id][r];
        }
        return count;
    }

    float env_reward_delta() {
        float reward = 0.0f;
        const int party_id = env_current_party();
        if (party_id < 0) {
            return reward;
        }
        // Dense party-local urgency toward unfinished must-dos / fresh preferred rides.
        reward -= kMustDoUrgencyCoef * static_cast<float>(remaining_must_do_count(party_id));
        reward -= kPrefUrgencyCoef * remaining_pref_mass(party_id);
        // Flush preference / must-do completion bonus earned since this party's last route.
        if (static_cast<size_t>(party_id) < pending_pref_reward_.size()) {
            reward += pending_pref_reward_[static_cast<size_t>(party_id)];
            pending_pref_reward_[static_cast<size_t>(party_id)] = 0.0f;
        }
        return reward;
    }

    float flush_pending_pref_reward_for_learners() {
        float total = 0.0f;
        for (int party_id = 0; party_id < parties_.count; ++party_id) {
            if (hybrid_crowd_heuristic_ && !is_focal_party(party_id)) {
                continue;
            }
            if (static_cast<size_t>(party_id) >= pending_pref_reward_.size()) {
                continue;
            }
            total += pending_pref_reward_[static_cast<size_t>(party_id)];
            pending_pref_reward_[static_cast<size_t>(party_id)] = 0.0f;
        }
        return total;
    }

    float unfulfilled_must_do_penalty() const {
        int64_t assigned = 0;
        int64_t remaining = 0;
        if (hybrid_crowd_heuristic_ || personal_mode_) {
            assigned = personal_stats_.must_dos_assigned;
            for (int party_id = 0; party_id < parties_.count; ++party_id) {
                if (!is_focal_party(party_id)) {
                    continue;
                }
                remaining += remaining_must_do_count(party_id);
            }
        } else {
            assigned = metrics_.must_dos_assigned;
            for (int party_id = 0; party_id < parties_.count; ++party_id) {
                remaining += remaining_must_do_count(party_id);
            }
        }
        if (assigned <= 0) {
            return 0.0f;
        }
        return -kUnfulfilledMustDoPenalty * static_cast<float>(remaining) /
               static_cast<float>(assigned);
    }

    float terminal_reward_bonus() {
        return unfulfilled_must_do_penalty() + flush_pending_pref_reward_for_learners();
    }

    PersonalDayStats personal_day_stats() const {
        PersonalDayStats out = personal_stats_;
        out.rides_completed = 0;
        for (int party_id = 0; party_id < parties_.count; ++party_id) {
            if (is_focal_party(party_id)) {
                out.rides_completed += parties_.rides_completed[party_id];
            }
        }
        return out;
    }

    DayMetricsResult env_finalize() {
        metrics_.wall_time_sec = 0.0;
        return metrics_;
    }

    bool env_is_done() const { return env_done_ && env_queue_pos_ >= env_queue_.size(); }

    bool env_ensure_routing_ready() {
        while (env_queue_pos_ >= env_queue_.size()) {
            env_queue_.clear();
            env_queue_pos_ = 0;
            if (env_done_ || wheel_.empty()) {
                env_done_ = true;
                return false;
            }
            if (!env_tick()) {
                env_done_ = true;
                return false;
            }
        }
        return true;
    }

    int env_peek_obs_batch(
        const int max_batch,
        std::vector<float>& flat_out,
        std::vector<int32_t>* party_ids_out = nullptr) {
        if (max_batch <= 0 || env_queue_pos_ >= env_queue_.size()) {
            return 0;
        }
        const int available = static_cast<int>(env_queue_.size() - env_queue_pos_);
        const int n = std::min(max_batch, available);
        flat_out.reserve(flat_out.size() + static_cast<size_t>(n) * kFlatObsDim);
        if (party_ids_out != nullptr) {
            party_ids_out->reserve(party_ids_out->size() + static_cast<size_t>(n));
        }
        for (int i = 0; i < n; ++i) {
            const int party_id = env_queue_[env_queue_pos_ + static_cast<size_t>(i)];
            const auto flat = build_observation(party_id, env_now_sec_).flat();
            flat_out.insert(flat_out.end(), flat.begin(), flat.end());
            if (party_ids_out != nullptr) {
                party_ids_out->push_back(party_id);
            }
        }
        return n;
    }

    bool env_apply_actions(
        const std::vector<int>& actions,
        std::vector<float>& rewards,
        bool& done,
        DayMetricsResult& metrics) {
        done = false;
        for (int action : actions) {
            rewards.push_back(env_reward_delta());
            env_apply_action(action);
        }
        if (!env_pump()) {
            done = true;
            metrics = env_finalize();
            if (!rewards.empty()) {
                rewards.back() += terminal_reward_bonus();
            }
            return false;
        }
        return true;
    }

private:
    static void append_deciding(const std::vector<int32_t>& src, std::vector<int32_t>& dst) {
        dst.insert(dst.end(), src.begin(), src.end());
    }

    void reset() {
        parties_ = PartyArrays{};
        for (auto& ride : rides_) {
            ride = Ride{};
            ride.status = RideStatus::Open;
        }
        wheel_ = TimingWheel{};
        metrics_ = DayMetricsResult{};
        spawn_schedule_.clear();
        total_guests_ = 0;
        active_walk_idx_.clear();
        next_viz_sample_sec_ = 0;
        pending_pref_reward_.clear();
        is_focal_.clear();
        focal_party_id_ = -1;
        hybrid_crowd_heuristic_ = false;
        soft_human_leave_ = false;
        play_mode_ = false;
        personal_mode_ = false;
        focal_policy_ = 0;
        focal_stats_ = FocalPartyStats{};
        personal_stats_ = PersonalDayStats{};
        focal_top3_ = {};
        owned_recording_ = DayRecording{};
    }

    void spawn_day(bool randomize_prefs = false) {
        const int total_guests = std::max(1000, static_cast<int>(std::round(rng_.normal(kTotalGuestsMean, kTotalGuestsStd))));

        std::vector<int32_t> sizes;
        std::vector<int32_t> spawns;
        std::vector<int32_t> leaves;
        std::vector<float> speeds;
        std::vector<std::array<float, kNumRides>> pref_rows;
        std::vector<std::array<uint8_t, kNumRides>> must_do_rows;

        int party_id = 0;
        int guests_assigned = 0;

        while (guests_assigned < total_guests) {
            const int size = std::max(1, static_cast<int>(std::round(rng_.normal(kPartySizeMean, kPartySizeStd))));
            guests_assigned += size;

            int spawn_sec;
            if (rng_.uniform01() < kSpawnRushFraction) {
                spawn_sec = static_cast<int>(std::round(rng_.normal(kSpawnRushMeanSec, kSpawnRushStdSec)));
                spawn_sec = std::clamp(spawn_sec, 0, kSpawnRushClampSec);
            } else {
                spawn_sec = static_cast<int>(std::round(rng_.normal(kSpawnDayMeanSec, kSpawnDayStdSec)));
                spawn_sec = std::clamp(spawn_sec, 0, kDaySeconds - kMinDwellSec);
            }

            int dwell = static_cast<int>(std::round(rng_.normal(kDwellMeanSec, kDwellStdSec)));
            dwell = std::max(kMinDwellSec, dwell);
            const int leave_sec = std::min(kDaySeconds, spawn_sec + dwell);

            const int must_do_count = rng_.randint(0, 5);
            std::array<uint8_t, kNumRides> must_do{};
            if (must_do_count > 0) {
                if (randomize_prefs) {
                    // Training: uniform sample without replacement.
                    std::array<int, kNumRides> pool{};
                    for (int i = 0; i < kNumRides; ++i) {
                        pool[static_cast<size_t>(i)] = i;
                    }
                    int remaining = kNumRides;
                    for (int pick = 0; pick < must_do_count; ++pick) {
                        const int idx = rng_.randint(0, remaining);
                        const int chosen = pool[static_cast<size_t>(idx)];
                        must_do[static_cast<size_t>(chosen)] = 1;
                        pool[static_cast<size_t>(idx)] = pool[static_cast<size_t>(remaining - 1)];
                        --remaining;
                    }
                } else {
                    // Play/watch/visualize: popularity-weighted without replacement.
                    std::array<double, kNumRides> weights{};
                    for (int i = 0; i < kNumRides; ++i) {
                        weights[static_cast<size_t>(i)] = std::max(1e-9, gd::kRidePopularity[i]);
                    }
                    for (int pick = 0; pick < must_do_count; ++pick) {
                        double total = 0.0;
                        for (double w : weights) {
                            total += w;
                        }
                        double r = rng_.uniform01() * total;
                        int chosen = 0;
                        for (int i = 0; i < kNumRides; ++i) {
                            r -= weights[static_cast<size_t>(i)];
                            if (r <= 0.0) {
                                chosen = i;
                                break;
                            }
                            chosen = i;
                        }
                        must_do[static_cast<size_t>(chosen)] = 1;
                        weights[static_cast<size_t>(chosen)] = 0.0;
                    }
                }
            }

            std::array<float, kNumRides> prefs{};
            for (int i = 0; i < kNumRides; ++i) {
                if (randomize_prefs) {
                    // Training: i.i.d. draws so the policy must read the pref vector.
                    prefs[i] = static_cast<float>(
                        kPrefRawEps + rng_.uniform01() * (1.0 - kPrefRawEps));
                } else {
                    const double noise =
                        1.0 + (rng_.uniform01() * 2.0 - 1.0) * kPrefPopularityNoise;
                    prefs[i] = static_cast<float>(gd::kRidePopularity[i] * noise);
                }
                if (must_do[i]) {
                    prefs[i] *= static_cast<float>(kMustDoPrefBoost);
                }
            }
            float sum = 0.0f;
            for (float p : prefs) {
                sum += p;
            }
            if (sum > 0.0f) {
                for (float& p : prefs) {
                    p /= sum;
                }
            }

            sizes.push_back(size);
            spawns.push_back(spawn_sec);
            leaves.push_back(leave_sec);
            speeds.push_back(party_effective_speed(rng_, size));
            pref_rows.push_back(prefs);
            must_do_rows.push_back(must_do);
            spawn_schedule_.emplace_back(spawn_sec, party_id);
            ++party_id;
        }

        const int n = party_id;
        parties_.count = n;
        parties_.party_size = std::move(sizes);
        parties_.spawn_sec = std::move(spawns);
        parties_.leave_sec = std::move(leaves);
        parties_.location_node_idx.assign(n, gd::kEntranceNodeIdx);
        parties_.effective_speed = std::move(speeds);
        parties_.state.assign(n, static_cast<int8_t>(PartyState::Walking));
        parties_.target_ride_id.assign(n, kRouteIdleCode);
        parties_.target_node_idx.assign(n, gd::kEntranceNodeIdx);
        parties_.walk_target_ride.assign(n, -1);
        parties_.preferences = std::move(pref_rows);
        parties_.must_do_remaining = std::move(must_do_rows);
        parties_.ride_history.assign(n, {});
        parties_.rides_completed.assign(n, 0);
        parties_.preference_order.resize(n);
        parties_.balk_sec.resize(n);
        active_walk_idx_.assign(n, -1);

        for (int i = 0; i < n; ++i) {
            compute_preference_order(parties_.preferences[i], parties_.must_do_remaining[i], parties_.preference_order[i]);
            compute_balk_sec(parties_.preferences[i], parties_.balk_sec[i]);
        }

        total_guests_ = guests_assigned;
        must_dos_assigned_at_spawn_ = 0;
        for (int i = 0; i < n; ++i) {
            for (int r = 0; r < kNumRides; ++r) {
                must_dos_assigned_at_spawn_ += parties_.must_do_remaining[i][r];
            }
        }
    }

    void update_wait_estimates(int now_sec) {
        for (int i = 0; i < kNumRides; ++i) {
            auto& ride = rides_[i];
            if (ride.status == RideStatus::Broken) {
                ride.current_wait = 9999.0;
            } else if (gd::kRideCapacityPerSec[i] <= 0.0) {
                ride.current_wait = 9999.0;
            } else {
                const int ahead = static_cast<int>(ride.pending_board.size()) + static_cast<int>(ride.on_ride.size());
                const double until_board = std::max(0.0, ride.next_board_sec - now_sec);
                ride.current_wait = until_board + ahead / gd::kRideCapacityPerSec[i];
            }
            open_mask_[i] = ride.status == RideStatus::Open;
            wait_arr_[i] = static_cast<float>(ride.current_wait);
        }
    }

    void maybe_sample(int now_sec) {
        if (now_sec < next_sample_sec_) {
            return;
        }
        if (now_sec > kDaySeconds) {
            return;
        }

        std::vector<double> valid;
        valid.reserve(kNumRides);
        for (float w : wait_arr_) {
            if (w < 9000.0f) {
                valid.push_back(w);
            }
        }
        if (!valid.empty()) {
            const double mean = std::accumulate(valid.begin(), valid.end(), 0.0) / valid.size();
            double var = 0.0;
            for (double w : valid) {
                const double d = w - mean;
                var += d * d;
            }
            var /= valid.size();
            metrics_.mean_wait_samples.push_back(mean);
            metrics_.wait_variance_samples.push_back(var);
        }
        next_sample_sec_ = now_sec + kMetricsSampleIntervalSec;
    }

    std::optional<std::vector<int>> maybe_breakdown(int ride_id, int now_sec) {
        auto& ride = rides_[ride_id];
        if (ride.status == RideStatus::Broken) {
            return std::nullopt;
        }
        if (rng_.uniform01() >= gd::kRideBreakdownProbSec[ride_id]) {
            return std::nullopt;
        }
        return trigger_breakdown(ride_id, now_sec);
    }

    std::vector<int> trigger_breakdown(int ride_id, int now_sec) {
        auto& ride = rides_[ride_id];
        if (ride.status == RideStatus::Broken) {
            return {};
        }

        ride.status = RideStatus::Broken;
        const int repair = rng_.randint(kBreakdownRepairMinSec, kBreakdownRepairMaxSec + 1);
        ride.broken_until = now_sec + repair;
        ride.generation += 1;
        open_mask_[ride_id] = false;
        wait_arr_[ride_id] = 9999.0f;

        wheel_.schedule(ride.broken_until, Event{EventType::BreakdownEnd, -1, static_cast<int16_t>(ride_id), static_cast<int16_t>(ride.generation)});

        std::vector<int> route_now;
        for (const auto& [pid, _] : ride.pending_board) {
            (void)_;
            route_now.push_back(pid);
            ride.evacuation.push_back(pid);
        }
        ride.pending_board.clear();

        for (int pid : ride.on_ride) {
            if (std::find(ride.evacuating_on_ride.begin(), ride.evacuating_on_ride.end(), pid) == ride.evacuating_on_ride.end()) {
                ride.evacuating_on_ride.push_back(pid);
            }
        }

        if (!ride.evacuation_active && (!ride.evacuation.empty() || !ride.evacuating_on_ride.empty())) {
            ride.evacuation_active = true;
            wheel_.schedule(now_sec + kEvacIntervalSec, Event{EventType::EvacuateParty, -1, static_cast<int16_t>(ride_id), static_cast<int16_t>(ride.generation)});
        }

        return route_now;
    }

    void on_breakdown(int ride_id, const std::vector<int>& route_at_entrance, int now_sec) {
        const int ride_node_idx = gd::kRideNodeIdx[ride_id];
        std::vector<int32_t> walkers;
        for (int pid = 0; pid < parties_.count; ++pid) {
            if (parties_.walk_target_ride[pid] == ride_id) {
                cancel_walk(pid, now_sec, false);
                walkers.push_back(pid);
            }
        }
        if (!walkers.empty()) {
            route_parties(walkers, now_sec);
        }

        if (!route_at_entrance.empty()) {
            for (int pid : route_at_entrance) {
                parties_.location_node_idx[pid] = ride_node_idx;
                parties_.state[pid] = static_cast<int8_t>(PartyState::Evacuating);
            }
            route_parties(to_i32(route_at_entrance), now_sec);
        }
    }

    void cancel_walk(int party_id, int now_sec, bool completed) {
        const int target_ride = parties_.walk_target_ride[party_id];
        if (target_ride >= 0) {
            rides_[target_ride].incoming = std::max(0, rides_[target_ride].incoming - 1);
            parties_.walk_target_ride[party_id] = -1;
        }
        if (recording_ != nullptr) {
            const int walk_idx = active_walk_idx_[party_id];
            if (walk_idx >= 0) {
                auto& walk = recording_->walks[static_cast<size_t>(walk_idx)];
                walk.end_sec = now_sec;
                walk.cancelled = completed ? 0 : 1;
                active_walk_idx_[party_id] = -1;
            }
        }
    }

    std::vector<int32_t> handle_arrive(int party_id, int now_sec) {
        cancel_walk(party_id, now_sec, true);
        parties_.location_node_idx[party_id] = parties_.target_node_idx[party_id];

        const int target_ride = parties_.target_ride_id[party_id];
        if (target_ride == kExitRideId) {
            parties_.state[party_id] = static_cast<int8_t>(PartyState::Exited);
            metrics_.parties_exited += 1;
            if (party_id == focal_party_id_) {
                focal_stats_.exited = 1;
                focal_stats_.exit_sec = now_sec;
            }
            return {};
        }
        if (target_ride == kRouteIdleCode) {
            return {party_id};
        }
        // Soft close: walkers who reach a ride after official close do not board.
        if (now_sec >= kDaySeconds) {
            return {party_id};
        }
        if (rides_[target_ride].status == RideStatus::Broken) {
            return {party_id};
        }

        parties_.state[party_id] = static_cast<int8_t>(PartyState::InQueue);
        schedule_boarding(target_ride, party_id, now_sec);
        return {};
    }

    void handle_ride_start(const Event& event, int now_sec) {
        auto& ride = rides_[event.ride_id];
        if (event.ride_generation != ride.generation) {
            return;
        }
        if (ride.pending_board.find(event.party_id) == ride.pending_board.end()) {
            return;
        }
        if (ride.status != RideStatus::Open) {
            return;
        }
        ride.pending_board.erase(event.party_id);
        ride.on_ride.push_back(event.party_id);
        parties_.state[event.party_id] = static_cast<int8_t>(PartyState::OnRide);
        wheel_.schedule(
            now_sec + gd::kRideDurationSec[event.ride_id],
            Event{EventType::RideComplete, event.party_id, event.ride_id, 0});
    }

    void handle_ride_complete(int party_id, int ride_id, int now_sec) {
        auto& ride = rides_[ride_id];
        ride.on_ride.erase(std::remove(ride.on_ride.begin(), ride.on_ride.end(), party_id), ride.on_ride.end());

        parties_.ride_history[party_id][ride_id] += 1;
        parties_.rides_completed[party_id] += 1;
        if (recording_ != nullptr) {
            recording_->ride_completions.push_back(
                PartyRideEvent{party_id, now_sec, static_cast<int16_t>(ride_id)});
        }
        const bool was_must_do = parties_.must_do_remaining[party_id][ride_id] != 0;
        const float pref = parties_.preferences[party_id][static_cast<size_t>(ride_id)];
        const int size = std::max(1, parties_.party_size[party_id]);
        metrics_.preference_score_sum += static_cast<double>(pref) * static_cast<double>(size);
        if (was_must_do) {
            metrics_.must_dos_completed += 1;
            const double latency =
                static_cast<double>(std::max(0, now_sec - parties_.spawn_sec[party_id]));
            metrics_.must_do_latency_sum_sec += latency;
            metrics_.must_do_latency_count += 1;
        }
        if (party_id == focal_party_id_) {
            focal_stats_.preference_score += pref;
            focal_stats_.completions.push_back(
                PartyRideEvent{party_id, now_sec, static_cast<int16_t>(ride_id)});
            for (int k = 0; k < 3; ++k) {
                if (focal_top3_[static_cast<size_t>(k)] == ride_id) {
                    focal_stats_.top3_hits += 1;
                    break;
                }
            }
            if (was_must_do) {
                focal_stats_.must_dos_completed += 1;
            }
            focal_stats_.rides_completed = parties_.rides_completed[party_id];
        }
        if (is_focal_party(party_id) && (personal_mode_ || hybrid_crowd_heuristic_)) {
            personal_stats_.preference_score_sum += static_cast<double>(pref);
            if (was_must_do) {
                personal_stats_.must_dos_completed += 1;
            }
        }
        // Preference reward only for ParkEnv learners (all parties, or focals in hybrid).
        const bool learner =
            hold_routing_ && party_id >= 0 &&
            static_cast<size_t>(party_id) < pending_pref_reward_.size() &&
            (!hybrid_crowd_heuristic_ || is_focal_party(party_id));
        if (learner) {
            const float elapsed =
                static_cast<float>(std::max(0, now_sec - parties_.spawn_sec[party_id]));
            const float time_factor = std::max(
                0.0f, 1.0f - kTimeDecay * elapsed / static_cast<float>(kDaySeconds));
            float bonus = kPrefRewardScale * pref_value(pref) * time_factor;
            if (was_must_do) {
                bonus += kMustDoCompletionBonus * time_factor;
            }
            pending_pref_reward_[static_cast<size_t>(party_id)] += bonus;
        }
        if (was_must_do) {
            parties_.must_do_remaining[party_id][ride_id] = 0;
            compute_preference_order(
                parties_.preferences[party_id], parties_.must_do_remaining[party_id], parties_.preference_order[party_id]);
            compute_balk_sec(parties_.preferences[party_id], parties_.balk_sec[party_id]);
        }

        metrics_.rides_completed += 1;
        parties_.location_node_idx[party_id] = gd::kRideNodeIdx[ride_id];
        parties_.state[party_id] = static_cast<int8_t>(PartyState::Walking);
    }

    void on_breakdown_end(int ride_id, int generation, int now_sec) {
        auto& ride = rides_[ride_id];
        if (generation != ride.generation || ride.status != RideStatus::Broken) {
            return;
        }
        ride.status = RideStatus::Open;
        ride.next_board_sec = static_cast<double>(now_sec);
        open_mask_[ride_id] = true;
    }

    std::vector<int32_t> handle_evacuate(const Event& event, int now_sec) {
        auto& ride = rides_[event.ride_id];
        if (event.ride_generation != ride.generation) {
            return {};
        }

        int pid = -1;
        if (!ride.evacuation.empty()) {
            pid = ride.evacuation.front();
            ride.evacuation.erase(ride.evacuation.begin());
        } else if (!ride.evacuating_on_ride.empty()) {
            pid = ride.evacuating_on_ride.front();
            ride.evacuating_on_ride.erase(ride.evacuating_on_ride.begin());
            ride.on_ride.erase(std::remove(ride.on_ride.begin(), ride.on_ride.end(), pid), ride.on_ride.end());
        } else {
            ride.evacuation_active = false;
            return {};
        }

        parties_.location_node_idx[pid] = gd::kRideNodeIdx[event.ride_id];
        parties_.state[pid] = static_cast<int8_t>(PartyState::Walking);

        if (!ride.evacuation.empty() || !ride.evacuating_on_ride.empty()) {
            wheel_.schedule(
                now_sec + kEvacIntervalSec,
                Event{EventType::EvacuateParty, -1, event.ride_id, static_cast<int16_t>(ride.generation)});
        } else {
            ride.evacuation_active = false;
        }

        return {pid};
    }

    void schedule_boarding(int ride_id, int party_id, int now_sec) {
        auto& ride = rides_[ride_id];
        if (ride.status != RideStatus::Open) {
            return;
        }
        int start_sec = std::max(now_sec, static_cast<int>(std::ceil(ride.next_board_sec)));
        if (start_sec <= now_sec) {
            start_sec = now_sec + 1;
        }
        ride.next_board_sec = start_sec + 1.0 / gd::kRideCapacityPerSec[ride_id];
        ride.pending_board[party_id] = start_sec;
        wheel_.schedule(
            start_sec,
            Event{EventType::RideStart, party_id, static_cast<int16_t>(ride_id), static_cast<int16_t>(ride.generation)});
    }

    static std::vector<int32_t> to_i32(const std::vector<int>& src) {
        return std::vector<int32_t>(src.begin(), src.end());
    }

    void route_parties(const std::vector<int32_t>& party_ids, int now_sec) {
        if (party_ids.empty()) {
            return;
        }

        std::vector<int32_t> ids = party_ids;
        std::sort(ids.begin(), ids.end());
        ids.erase(
            std::remove_if(ids.begin(), ids.end(), [&](int pid) {
                return parties_.state[pid] == static_cast<int8_t>(PartyState::Exited);
            }),
            ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        if (ids.empty()) {
            return;
        }

        if (bc_out_ != nullptr) {
            const int32_t wave_id = bc_wave_counter_++;
            for (int pid : ids) {
                const int target = route_one(
                    pid, now_sec, parties_, open_mask_, wait_arr_, duration_arr_, rng_.uniform01());
                bc_out_->push_back(
                    {build_observation(pid, now_sec), action_from_target(target), wave_id});
                assign_route(pid, target, now_sec);
            }
            return;
        }

        if (hold_routing_ && hybrid_crowd_heuristic_) {
            std::vector<int32_t> others;
            std::vector<int32_t> focals;
            others.reserve(ids.size());
            focals.reserve(8);
            for (int pid : ids) {
                if (is_focal_party(pid) || pid == focal_party_id_) {
                    focals.push_back(pid);
                } else {
                    others.push_back(pid);
                }
            }
            for (int pid : others) {
                const int target = route_one(
                    pid, now_sec, parties_, open_mask_, wait_arr_, duration_arr_, rng_.uniform01());
                assign_route(pid, target, now_sec);
            }
            if (!focals.empty()) {
                env_queue_ = std::move(focals);
                env_queue_pos_ = 0;
                env_now_sec_ = now_sec;
            }
            return;
        }

        if (hold_routing_) {
            env_queue_ = std::move(ids);
            env_queue_pos_ = 0;
            env_now_sec_ = now_sec;
            return;
        }

        route_batch(
            ids,
            now_sec,
            parties_,
            open_mask_,
            wait_arr_,
            duration_arr_,
            rng_,
            [&](int party_id, int target) { assign_route(party_id, target, now_sec); });
    }

    void assign_route(int party_id, int target, int now_sec) {
        if (parties_.state[party_id] == static_cast<int8_t>(PartyState::Exited)) {
            return;
        }

        cancel_walk(party_id, now_sec, false);
        const int from_idx = parties_.location_node_idx[party_id];
        const float speed = parties_.effective_speed[party_id];

        if (target == kExitRideId) {
            const int dest_idx = gd::kEntranceNodeIdx;
            const int variant = sample_walk_variant(rng_, from_idx, dest_idx);
            const int walk = party_walk_sec_variant(from_idx, dest_idx, speed, variant);
            parties_.target_ride_id[party_id] = kExitRideId;
            parties_.target_node_idx[party_id] = dest_idx;
            parties_.state[party_id] = static_cast<int8_t>(PartyState::Walking);
            record_walk(party_id, now_sec, walk, from_idx, dest_idx, kExitRideId, variant);
            wheel_.schedule(now_sec + walk, Event{EventType::ArriveAtDestination, party_id, -1, 0});
            return;
        }

        if (target == kRouteIdleCode) {
            const int dest_idx = random_idle_node_idx(rng_, from_idx);
            const int variant = sample_walk_variant(rng_, from_idx, dest_idx);
            const int walk = party_walk_sec_variant(from_idx, dest_idx, speed, variant);
            parties_.target_ride_id[party_id] = kRouteIdleCode;
            parties_.target_node_idx[party_id] = dest_idx;
            parties_.state[party_id] = static_cast<int8_t>(PartyState::Walking);
            record_walk(party_id, now_sec, walk, from_idx, dest_idx, kRouteIdleCode, variant);
            wheel_.schedule(now_sec + walk, Event{EventType::ArriveAtDestination, party_id, -1, 0});
            return;
        }

        const int ride_id = target;
        const int dest_idx = gd::kRideNodeIdx[ride_id];
        const int variant = sample_walk_variant(rng_, from_idx, dest_idx);
        const int walk = party_walk_sec_variant(from_idx, dest_idx, speed, variant);
        parties_.target_ride_id[party_id] = ride_id;
        parties_.target_node_idx[party_id] = dest_idx;
        parties_.state[party_id] = static_cast<int8_t>(PartyState::Walking);
        parties_.walk_target_ride[party_id] = ride_id;
        rides_[ride_id].incoming += 1;
        record_walk(party_id, now_sec, walk, from_idx, dest_idx, ride_id, variant);
        wheel_.schedule(now_sec + walk, Event{EventType::ArriveAtDestination, party_id, -1, 0});
    }

    bool env_tick() {
        auto [now_sec, events] = wheel_.pop_next();
        if (now_sec > kSimHorizonSec) {
            return false;
        }
        env_now_sec_ = now_sec;

        update_wait_estimates(now_sec);
        maybe_sample(now_sec);
        maybe_record_ride_sample(now_sec);

        if (now_sec < kDaySeconds) {
            for (int ride_id = 0; ride_id < kNumRides; ++ride_id) {
                auto route_now = maybe_breakdown(ride_id, now_sec);
                if (route_now.has_value()) {
                    metrics_.breakdown_count += 1;
                    on_breakdown(ride_id, *route_now, now_sec);
                    if (!env_queue_.empty()) {
                        return true;
                    }
                }
            }
        }

        std::vector<int32_t> deciding;
        deciding.reserve(events.size());

        for (const auto& event : events) {
            switch (event.type) {
                case EventType::PartySpawn:
                    parties_.location_node_idx[event.party_id] = gd::kEntranceNodeIdx;
                    deciding.push_back(event.party_id);
                    break;
                case EventType::ArriveAtDestination:
                    append_deciding(handle_arrive(event.party_id, now_sec), deciding);
                    break;
                case EventType::RideStart:
                    handle_ride_start(event, now_sec);
                    break;
                case EventType::RideComplete:
                    deciding.push_back(event.party_id);
                    handle_ride_complete(event.party_id, event.ride_id, now_sec);
                    break;
                case EventType::BreakdownEnd:
                    on_breakdown_end(event.ride_id, event.ride_generation, now_sec);
                    break;
                case EventType::EvacuateParty:
                    append_deciding(handle_evacuate(event, now_sec), deciding);
                    break;
            }
        }

        if (!deciding.empty()) {
            route_parties(deciding, now_sec);
            if (!env_queue_.empty()) {
                return true;
            }
        }
        return !wheel_.empty();
    }

    Observation build_observation(int party_id, int now_sec) const {
        Observation obs{};
        float remaining_pref = 0.0f;
        for (int i = 0; i < kNumRides; ++i) {
            obs.guest[static_cast<size_t>(i)] = parties_.preferences[party_id][i];
            if (parties_.ride_history[party_id][i] == 0) {
                remaining_pref += pref_value(parties_.preferences[party_id][i]);
            }
        }
        obs.guest[34] = remaining_pref;
        obs.guest[35] = parties_.effective_speed[party_id] / 2.0f;
        obs.guest[36] = static_cast<float>(parties_.leave_sec[party_id] - now_sec) / static_cast<float>(kDaySeconds);
        obs.guest[37] = static_cast<float>(parties_.location_node_idx[party_id]) / static_cast<float>(gd::kNumNodes);
        obs.guest[38] = parties_.rides_completed[party_id] / 20.0f;
        int must_count = 0;
        for (int i = 0; i < kNumRides; ++i) {
            must_count += parties_.must_do_remaining[party_id][i];
        }
        obs.guest[39] = static_cast<float>(must_count) / 5.0f;
        obs.guest[40] = gd::kNodeIdxToRide[parties_.location_node_idx[party_id]] >= 0 ? 1.0f : 0.0f;
        obs.guest[41] = parties_.state[party_id] / 16.0f;
        obs.guest[42] = static_cast<float>(std::max(0, now_sec - parties_.spawn_sec[party_id])) /
                        static_cast<float>(kDaySeconds);

        const int node_idx = parties_.location_node_idx[party_id];
        const int current_ride = gd::kNodeIdxToRide[node_idx];
        float speed = parties_.effective_speed[party_id];
        if (speed < 0.1f) {
            speed = 0.1f;
        }
        const double walk_scale = kBaseWalkingSpeed / static_cast<double>(speed);

        double mean = 0.0;
        int broken = 0;
        int valid = 0;
        for (int r = 0; r < kNumRides; ++r) {
            if (!open_mask_[r]) {
                ++broken;
            }
            if (wait_arr_[r] < 9000.0f) {
                mean += wait_arr_[r];
                ++valid;
            }
        }
        if (valid > 0) {
            mean /= valid;
        }
        const float mean_wait_feat = static_cast<float>(mean / 3600.0);

        for (int r = 0; r < kNumRides; ++r) {
            const size_t base = static_cast<size_t>(r * kRideDynamicFeatDim);
            const float wait_feat = std::min(wait_arr_[r], 3600.0f) / 3600.0f;
            obs.ride[base + 0] = wait_feat;
            obs.ride[base + 1] = static_cast<float>(rides_[r].incoming) / 100.0f;
            obs.ride[base + 2] = open_mask_[r] ? 1.0f : 0.0f;
            obs.ride[base + 3] = static_cast<float>(duration_arr_[r]) / 900.0f;
            obs.ride[base + 4] = static_cast<float>(gd::kRideCapacityPerSec[r]);
            float walk_feat = 0.0f;
            if (current_ride == r) {
                walk_feat = 0.0f;  // already at this ride entrance
            } else {
                const float walk_sec = static_cast<float>(
                    std::max(1, static_cast<int>(std::ceil(gd::kBaseWalkToRides[node_idx][r] * walk_scale))));
                walk_feat = std::min(walk_sec, 3600.0f) / 3600.0f;
            }
            obs.ride[base + 5] = walk_feat;
            obs.ride[base + 6] =
                std::min(static_cast<float>(parties_.ride_history[party_id][r]), 10.0f) / 10.0f;
            obs.ride[base + 7] = parties_.must_do_remaining[party_id][r] != 0 ? 1.0f : 0.0f;
            obs.ride[base + 8] = parties_.ride_history[party_id][r] == 0
                                     ? pref_value(parties_.preferences[party_id][static_cast<size_t>(r)])
                                     : 0.0f;
            obs.ride[base + 9] = std::min(walk_feat + wait_feat, 2.0f);
            obs.ride[base + 10] = std::max(-1.0f, std::min(1.0f, wait_feat - mean_wait_feat));
        }

        obs.env[0] = static_cast<float>(now_sec) / static_cast<float>(kDaySeconds);
        obs.env[1] = mean_wait_feat;
        obs.env[2] = static_cast<float>(broken) / static_cast<float>(kNumRides);
        return obs;
    }

    void record_walk(
        int party_id,
        int now_sec,
        int walk_sec,
        int from_idx,
        int to_idx,
        int target,
        int path_variant) {
        if (recording_ == nullptr) {
            return;
        }
        WalkRecord rec{};
        rec.party_id = party_id;
        rec.start_sec = now_sec;
        rec.end_sec = now_sec + walk_sec;
        rec.planned_end_sec = now_sec + walk_sec;
        rec.from_idx = static_cast<int16_t>(from_idx);
        rec.to_idx = static_cast<int16_t>(to_idx);
        rec.target_ride = static_cast<int16_t>(target);
        rec.path_variant = static_cast<int16_t>(path_variant);
        rec.cancelled = 0;
        active_walk_idx_[party_id] = static_cast<int>(recording_->walks.size());
        recording_->walks.push_back(rec);
    }

    void maybe_record_ride_sample(int now_sec) {
        if (recording_ == nullptr) {
            return;
        }
        if (now_sec > kDaySeconds) {
            return;
        }
        if (now_sec < next_viz_sample_sec_) {
            return;
        }
        RideSample sample{};
        sample.sec = now_sec;
        for (int i = 0; i < kNumRides; ++i) {
            sample.wait[static_cast<size_t>(i)] = wait_arr_[i];
            sample.broken[static_cast<size_t>(i)] =
                rides_[i].status == RideStatus::Broken ? 1 : 0;
            sample.queue_len[static_cast<size_t>(i)] =
                static_cast<int32_t>(rides_[i].pending_board.size());
        }
        recording_->ride_samples.push_back(sample);
        next_viz_sample_sec_ = now_sec + viz_sample_interval_sec_;
    }

    void finalize_recording() {
        if (recording_ == nullptr) {
            return;
        }
        recording_->parties.clear();
        recording_->parties.reserve(static_cast<size_t>(parties_.count));
        for (int pid = 0; pid < parties_.count; ++pid) {
            PartyInfo info{};
            info.party_id = pid;
            info.size = parties_.party_size[pid];
            info.spawn_sec = parties_.spawn_sec[pid];
            info.leave_sec = parties_.leave_sec[pid];
            info.rides_completed = parties_.rides_completed[pid];
            recording_->parties.push_back(info);
        }
        // Close any still-active walks at the end of the drain window.
        for (int pid = 0; pid < parties_.count; ++pid) {
            const int walk_idx = active_walk_idx_[pid];
            if (walk_idx >= 0) {
                auto& walk = recording_->walks[static_cast<size_t>(walk_idx)];
                walk.end_sec = std::max(walk.start_sec, kSimHorizonSec);
                walk.cancelled = 1;
                active_walk_idx_[pid] = -1;
            }
        }
    }

    Rng rng_;
    PartyArrays parties_;
    std::array<Ride, kNumRides> rides_{};
    TimingWheel wheel_;
    DayMetricsResult metrics_;
    std::vector<std::pair<int, int>> spawn_schedule_;
    int total_guests_ = 0;
    int64_t must_dos_assigned_at_spawn_ = 0;
    int next_sample_sec_ = 0;
    std::array<bool, kNumRides> open_mask_{};
    std::array<float, kNumRides> wait_arr_{};
    std::array<int, kNumRides> duration_arr_ = [] {
        std::array<int, kNumRides> arr{};
        for (int i = 0; i < kNumRides; ++i) {
            arr[i] = gd::kRideDurationSec[i];
        }
        return arr;
    }();

    bool hold_routing_ = false;
    bool hybrid_crowd_heuristic_ = false;
    bool soft_human_leave_ = false;
    bool play_mode_ = false;
    bool personal_mode_ = false;
    int focal_policy_ = 0;  // 0=human, 1=heuristic, 2=ppo
    int focal_party_id_ = -1;
    std::vector<uint8_t> is_focal_;
    FocalPartyStats focal_stats_{};
    PersonalDayStats personal_stats_{};
    std::array<int16_t, 3> focal_top3_{};
    DayRecording owned_recording_{};
    bool env_done_ = false;
    int env_now_sec_ = 0;
    std::vector<int32_t> env_queue_;
    size_t env_queue_pos_ = 0;
    std::vector<float> pending_pref_reward_;
    std::vector<BCSample>* bc_out_ = nullptr;
    int32_t bc_wave_counter_ = 0;

    DayRecording* recording_ = nullptr;
    int viz_sample_interval_sec_ = 60;
    int next_viz_sample_sec_ = 0;
    std::vector<int> active_walk_idx_;
};

int route_one_for_test_impl(const RouteOneTestInput& input) {
    PartyArrays parties;
    parties.count = 1;
    parties.leave_sec = {input.leave_sec};
    parties.location_node_idx = {input.node_idx};
    parties.effective_speed = {input.speed};
    parties.preference_order = {input.preference_order};
    parties.preferences = {input.preferences};
    parties.balk_sec = {input.balk_sec};
    parties.ride_history = {input.ride_history};
    return route_one(
        0,
        input.now_sec,
        parties,
        input.open_mask,
        input.wait_times,
        input.durations,
        input.rand_u01);
}

}  // namespace detail

DisruptionResult forecast_disruption(const DisruptionSnapshot& s, uint64_t seed,
                                     double walk_decay, double wait_decay, double diversion) {
    namespace gd = graph_data;
    constexpr int tick = 300;
    constexpr int end = kForecastTicks * tick;
    struct Arrival { int sec; int size; };
    std::array<std::vector<Arrival>, kNumRides> arrivals;
    DisruptionResult result;
    auto check = [](double x, double min, double max) {
        if (!(x >= min && x <= max)) throw std::invalid_argument("Invalid disruption snapshot");
    };
    check(walk_decay, 1, 86400);
    check(wait_decay, 1, 86400);
    check(diversion, 0, 1);
    for (int r = 0; r < kNumRides; ++r) {
        check(s.wait_sec[r], -1, 18000);
        check(s.prior_sec[r], -1, 18000);
        check(s.elapsed_sec[r], 0, 1800);
        check(s.background[r], 0, 3);
        check(s.attraction[r], 0, 10);
    }
    // Only simulate the parties whose destination changed. Ordinary arrivals are
    // identical in both branches and are integrated as service seconds below.
    for (int src = 0; src < kNumRides; ++src) {
        if (s.prior_sec[src] < 0 || s.wait_sec[src] >= 0) continue;
        detail::Rng rng(seed * kNumRides + src);
        int repair = end;
        for (int t = 0; t < kForecastTicks; ++t) {
            check(s.reopen_hazard[t][src], 0, 1);
            if (rng.uniform01() < s.reopen_hazard[t][src]) {
                repair = (t + 1) * tick;
                break;
            }
        }
        RideValues cdf{};
        double total = 0;
        for (int dst = 0; dst < kNumRides; ++dst) {
            check(s.walk_sec[src][dst], -1, 86400);
            if (s.wait_sec[dst] >= 0 && s.walk_sec[src][dst] >= 0) {
                total += gd::kRidePopularity[dst] * s.attraction[dst] *
                         std::exp(-s.walk_sec[src][dst] / walk_decay - s.wait_sec[dst] / wait_decay);
            }
            cdf[dst] = total;
        }
        auto redirect = [&](int depart, int size) {
            ++result.displaced;
            const double speed = detail::party_effective_speed(rng, size);
            const double choice = rng.uniform01();
            const double stay = rng.uniform01();
            const int dst = static_cast<int>(std::upper_bound(cdf.begin(), cdf.end(), choice * total) - cdf.begin());
            if (dst == kNumRides || stay >= diversion || depart > end) {
                ++result.outside;
                return;
            }
            const double walk = s.walk_sec[src][dst] * kBaseWalkingSpeed / std::max(.1, speed);
            const int eta = depart + std::max(1, static_cast<int>(std::ceil(walk)));
            // Earlier arrivals are already reflected in the observed queues.
            if (eta > 0 && eta <= end) arrivals[dst].push_back({eta, size});
            for (int t = 0; t < kForecastTicks; ++t) {
                const int at = (t + 1) * tick;
                if (depart <= at && at < eta) ++result.walking[t][dst];
            }
        };
        const int onset = -static_cast<int>(s.elapsed_sec[src]);
        const double capacity = gd::kRideCapacityPerSec[src];
        auto party_size = [&]() {
            return std::max(1, static_cast<int>(std::round(rng.normal(kPartySizeMean, kPartySizeStd))));
        };
        int queued = static_cast<int>(std::round(capacity * s.prior_sec[src]));
        for (int depart = onset; queued > 0 && depart <= end; depart += kEvacIntervalSec) {
            int size = std::min(queued, party_size());
            queued -= size;
            redirect(depart, size);
        }
        // Parties approaching the broken ride until it reopens.
        const double flow = capacity * s.background[src];
        if (flow > 0) {
            for (double at = onset; at < repair;) {
                int size = party_size();
                redirect(static_cast<int>(at), size);
                at += size / flow;
            }
        }
    }
    for (int dst = 0; dst < kNumRides; ++dst) {
        auto& events = arrivals[dst];
        if (events.empty()) continue;
        std::sort(events.begin(), events.end(), [](Arrival a, Arrival b) { return a.sec < b.sec; });
        // Snapshot both queues at the observed backlog. Service is in guests,
        // preserving fractional seconds and excluding parties already on board.
        detail::Ride baseline, disrupted;
        baseline.next_board_sec = disrupted.next_board_sec = s.wait_sec[dst];
        int last = 0;
        auto advance = [&](int now) {
            const double work = (now - last) * s.background[dst];
            for (auto ride : {&baseline, &disrupted})
                ride->next_board_sec = std::max(double(now), ride->next_board_sec + work);
            last = now;
        };
        size_t i = 0;
        for (int t = 0; t < kForecastTicks; ++t) {
            const int at = (t + 1) * tick;
            while (i < events.size() && events[i].sec <= at) {
                advance(events[i].sec);
                disrupted.next_board_sec += events[i].size / gd::kRideCapacityPerSec[dst];
                ++i;
            }
            advance(at);
            result.arrivals[t][dst] = static_cast<double>(i);
            result.extra_wait_sec[t][dst] = disrupted.next_board_sec - baseline.next_board_sec;
        }
    }
    return result;
}

int route_one_for_test(const RouteOneTestInput& input) {
    return detail::route_one_for_test_impl(input);
}

std::array<float, kFlatObsDim> Observation::flat() const {
    std::array<float, kFlatObsDim> out{};
    size_t idx = 0;
    for (float v : guest) {
        out[idx++] = v;
    }
    for (float v : ride) {
        out[idx++] = v;
    }
    for (float v : env) {
        out[idx++] = v;
    }
    return out;
}

int action_from_target(int target_ride_id) {
    if (target_ride_id == kExitRideId) {
        return kNumRides;
    }
    if (target_ride_id == kRouteIdleCode) {
        return kNumRides + 1;
    }
    return target_ride_id;
}

int target_from_action(int action) {
    if (action == kNumRides) {
        return kExitRideId;
    }
    if (action == kNumRides + 1) {
        return kRouteIdleCode;
    }
    // Guard against out-of-range actions (valid: 0..kNumActions-1).
    if (action < 0 || action >= kNumRides) {
        return kRouteIdleCode;
    }
    return action;
}

std::vector<BCSample> collect_bc_dataset(const int num_days, const uint64_t seed_start) {
    std::vector<BCSample> samples;
    samples.reserve(static_cast<size_t>(num_days) * 50000);
    for (int day = 0; day < num_days; ++day) {
        detail::Simulator sim(seed_start + static_cast<uint64_t>(day));
        sim.set_bc_recorder(&samples);
        sim.run(/*randomize_prefs=*/true);
    }
    return samples;
}

struct ParkEnv::Impl {
    std::unique_ptr<detail::Simulator> sim;
    uint64_t seed = 0;
    float episode_reward = 0.0f;
};

ParkEnv::ParkEnv(const uint64_t seed) : impl_(new Impl()) {
    impl_->seed = seed;
    impl_->sim = std::make_unique<detail::Simulator>(seed);
}

ParkEnv::~ParkEnv() {
    delete impl_;
}

ParkEnv::ParkEnv(ParkEnv&& other) noexcept : impl_(other.impl_) {
    other.impl_ = nullptr;
}

ParkEnv& ParkEnv::operator=(ParkEnv&& other) noexcept {
    if (this != &other) {
        delete impl_;
        impl_ = other.impl_;
        other.impl_ = nullptr;
    }
    return *this;
}

Observation ParkEnv::reset(const uint64_t seed) {
    impl_->seed = seed;
    impl_->episode_reward = 0.0f;
    impl_->sim = std::make_unique<detail::Simulator>(seed);
    impl_->sim->env_begin(seed);
    impl_->sim->env_pump();
    return impl_->sim->env_build_obs(impl_->sim->env_current_party());
}

void ParkEnv::reset_personal(const uint64_t seed, const int n_focals) {
    impl_->seed = seed;
    impl_->episode_reward = 0.0f;
    impl_->sim = std::make_unique<detail::Simulator>(seed);
    impl_->sim->env_begin_personal(seed, n_focals);
    impl_->sim->env_pump();
}

PersonalDayStats ParkEnv::personal_stats() const {
    return impl_->sim->personal_day_stats();
}

EnvStepResult ParkEnv::step(const int action) {
    EnvStepResult result{};
    result.reward = impl_->sim->env_reward_delta();
    impl_->episode_reward += result.reward;
    impl_->sim->env_apply_action(action);

    if (impl_->sim->env_pump()) {
        result.has_obs = true;
        result.obs = impl_->sim->env_build_obs(impl_->sim->env_current_party());
        return result;
    }

    result.done = true;
    result.has_obs = false;
    result.metrics = impl_->sim->env_finalize();
    const float terminal = impl_->sim->terminal_reward_bonus();
    result.reward += terminal;
    impl_->episode_reward += terminal;
    return result;
}

RolloutBatchResult ParkEnv::exchange_batch(const std::vector<int>& actions, const int max_obs) {
    RolloutBatchResult result{};
    if (!actions.empty()) {
        impl_->sim->env_apply_actions(actions, result.rewards, result.episode_done, result.metrics);
        result.n_rewards = static_cast<int>(result.rewards.size());
        for (float reward : result.rewards) {
            impl_->episode_reward += reward;
        }
        if (result.episode_done) {
            return result;
        }
    }

    if (max_obs <= 0) {
        return result;
    }

    if (!impl_->sim->env_ensure_routing_ready()) {
        result.episode_done = true;
        if (result.n_rewards == 0) {
            result.metrics = impl_->sim->env_finalize();
        }
        return result;
    }

    result.n_obs = impl_->sim->env_peek_obs_batch(max_obs, result.obs, &result.party_ids);
    return result;
}

DayMetricsResult run_day(const uint64_t seed) {
    detail::Simulator sim(seed);
    return sim.run();
}

DayRecording record_day(const uint64_t seed, const int sample_interval_sec) {
    DayRecording recording;
    detail::Simulator sim(seed);
    sim.set_recording(&recording, sample_interval_sec);
    sim.run();
    return recording;
}

PlayDayResult run_play_day(
    const uint64_t seed,
    const FocalPartyConfig& focal,
    const int sample_interval_sec,
    const bool record) {
    PlayDayResult out;
    detail::Simulator sim(seed);
    if (record) {
        sim.set_recording(&out.recording, sample_interval_sec);
    }
    out.metrics = sim.run_focal(focal);
    out.focal = sim.env_focal_stats();
    if (record) {
        out.recording.metrics = out.metrics;
    }
    return out;
}

void ParkEnv::reset_play(
    const uint64_t seed,
    const FocalPartyConfig& focal,
    const bool crowd_auto_heuristic,
    const int focal_policy,
    const bool soft_human_leave,
    const bool enable_recording,
    const int sample_interval_sec) {
    impl_->seed = seed;
    impl_->episode_reward = 0.0f;
    impl_->sim = std::make_unique<detail::Simulator>(seed);
    impl_->sim->env_begin_play(
        seed,
        focal,
        crowd_auto_heuristic,
        focal_policy,
        soft_human_leave,
        enable_recording,
        sample_interval_sec);
}

PlayStepResult ParkEnv::play_advance() {
    return impl_->sim->play_advance_step();
}

void ParkEnv::play_apply_human_action(const int action) {
    impl_->sim->env_apply_action(action);
}

void ParkEnv::play_apply_ppo_actions(const std::vector<int>& actions) {
    for (int action : actions) {
        // Skip reward accounting; interactive play does not train.
        impl_->sim->env_apply_action(action);
    }
}

void ParkEnv::play_update_focal_preferences(const FocalPartyConfig& focal) {
    impl_->sim->update_focal_preferences(focal);
}

int ParkEnv::play_focal_state() const {
    return impl_->sim->env_focal_state();
}

std::array<int16_t, kNumRides> ParkEnv::play_focal_ride_history() const {
    return impl_->sim->env_focal_ride_history();
}

const DayRecording& ParkEnv::play_recording() const {
    return impl_->sim->env_owned_recording();
}

FocalPartyStats ParkEnv::play_focal_stats() const {
    return impl_->sim->env_focal_stats();
}

int ParkEnv::play_now_sec() const {
    return impl_->sim->env_now_sec();
}

int ParkEnv::play_focal_party_id() const {
    return impl_->sim->env_focal_stats().party_id;
}

bool ParkEnv::play_done() const {
    return impl_->sim->env_is_done();
}

}  // namespace park
