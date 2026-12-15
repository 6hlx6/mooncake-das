#pragma once

#include <algorithm>
#include <map>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace mooncake::rdma {

// Immutable after install. The same name must denote the same plane on
// every participating host. An absent variable preserves classic selection.
class NicPlanes {
   public:
    bool configure(const char *spec) {
        planes_.clear();
        enabled_ = spec != nullptr;
        if (!enabled_) return true;
        std::string_view rest(spec);
        std::map<std::string, std::string> parsed;
        for (;;) {
            auto end = rest.find(',');
            auto item = rest.substr(0, end);
            auto eq = item.find('=');
            if (eq == item.npos || eq == 0 || eq + 1 == item.size() ||
                item.find('=', eq + 1) != item.npos ||
                item.find_first_of(" \t\r\n") != item.npos ||
                !parsed.emplace(item.substr(0, eq), item.substr(eq + 1)).second)
                return false;
            if (end == rest.npos) break;
            rest.remove_prefix(end + 1);
        }
        planes_.swap(parsed);
        return true;
    }

    bool enabled() const { return enabled_; }

    bool allows(const std::string &local, const std::string &peer) const {
        if (!enabled_) return true;
        auto a = planes_.find(local), b = planes_.find(peer);
        return a != planes_.end() && b != planes_.end() &&
               a->second == b->second;
    }

   private:
    bool enabled_ = false;
    std::map<std::string, std::string> planes_;
};

struct NicPair {
    int local = -1;
    int peer = -1;
};

// Index keys using the published device order on each side. A negative
// preference excludes a NIC, zero means fallback and one means preferred.
template <class Devices, class Keys, class LocalRank, class PeerRank,
          class Available, class Affinity, class Random>
NicPair selectPair(const NicPlanes &planes, const Devices &local,
                   const Devices &peer, const Keys &lkeys, const Keys &rkeys,
                   std::string_view hint, LocalRank localRank,
                   PeerRank peerRank, Available available, Affinity affinity,
                   bool round_robin, Random random, bool probe = false) {
    // Reuse storage across slices. Only equally ranked, usable pairs compete.
    thread_local std::vector<NicPair> best;
    best.clear();
    std::tuple<bool, int, int, bool> score{};
    for (size_t i = 0; i < local.size() && i < lkeys.size(); ++i) {
        if (!lkeys[i]) continue;
        const auto &src = local[i].name;
        int a = localRank(i);
        if (a < 0) continue;
        for (size_t j = 0; j < peer.size() && j < rkeys.size(); ++j) {
            const auto &dst = peer[j].name;
            if (!rkeys[j] || !planes.allows(src, dst)) continue;
            int b = peerRank(j);
            if (b < 0) continue;
            // Honor a feasible request hint, then maximize near endpoints.
            // Prefer source locality on ties, then the legacy peer hint.
            auto candidate = std::make_tuple(src == hint, a + b, a,
                                             bool(affinity(src, dst)));
            if (candidate < score || !available(i, j)) continue;
            NicPair pair{static_cast<int>(i), static_cast<int>(j)};
            if (probe) return pair;
            if (candidate > score) {
                best.clear();
                score = candidate;
            }
            best.push_back(pair);
        }
    }
    if (best.empty()) return {};
    if (best.size() == 1) return best.front();
    thread_local size_t cursor = 0;
    return best[(round_robin ? cursor++ : random()) % best.size()];
}

}  // namespace mooncake::rdma
