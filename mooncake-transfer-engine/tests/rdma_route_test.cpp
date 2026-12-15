#include "hip_topology.h"
#include "transport/rdma_transport/rdma_route.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
void check(bool ok, int line) {
    if (!ok) {
        std::fprintf(stderr, "RDMA route check failed at line %d\n", line);
        std::exit(1);
    }
}
#define EXPECT(expr) check((expr), __LINE__)

struct Device {
    std::string name;
};
struct Entry {
    std::vector<std::string> preferred_hca, avail_hca;
};
}  // namespace

int main() {
    using namespace mooncake;
    std::istringstream props("domain 2\nlocation_id 12563\n");
    EXPECT(hip_oam::pciAddress(props) == "0002:31:02.3");
    std::istringstream missing("location_id 12544\n");
    EXPECT(hip_oam::pciAddress(missing).empty());
    Entry tied{{"a", "b"}, {"c"}};
    EXPECT(!hip_oam::promote(tied, Entry{{"d"}, {}}));
    EXPECT(!hip_oam::promote(tied, Entry{{"a", "b"}, {}}));
    EXPECT(hip_oam::promote(tied, Entry{{"b"}, {}}));
    EXPECT(tied.preferred_hca.front() == "b" && tied.avail_hca.size() == 2);
    EXPECT(!hip_oam::promote(tied, Entry{{"a"}, {}}));
    std::vector<Entry> entries{{{"a", "b"}, {}}, {{"b"}, {"a"}}};
    std::map<std::string, hip_oam::Gpu> visible{{"0000:71:00.0", {1, true}},
                                                {"0000:31:00.0", {0, false}}};
    int changes = 0;
    auto report = [&](auto...) { ++changes; };
    hip_oam::complete(visible, {{2, "0000:31:00.0"}}, entries, report);
    EXPECT(!changes);
    hip_oam::complete(visible, {{3, "0000:71:00.0"}, {2, "0000:31:00.0"}},
                      entries, report);
    EXPECT(changes == 1 && entries[0].preferred_hca.front() == "b");

    rdma::NicPlanes planes;
    EXPECT(planes.configure(nullptr) && !planes.enabled());
    EXPECT(planes.allows("a", "b"));
    for (auto bad : {"", "a", "=A", "a=", "a=A,", "a=A,a=B", "a=A=B"}) {
        EXPECT(!planes.configure(bad));
        EXPECT(!planes.allows("a", "a"));
    }
    EXPECT(planes.configure("a=red,b=blue,c=green,d=red"));
    EXPECT(planes.allows("a", "d"));
    EXPECT(!planes.allows("a", "b") && !planes.allows("b", "c"));
    EXPECT(!planes.allows("a", "unknown") && !planes.allows("unknown", "a"));
    std::vector<Device> local{{"a"}, {"b"}, {"c"}, {"d"}};
    std::vector<Device> peer{{"c"}, {"d"}, {"a"}, {"b"}};
    std::vector<int> lkey{1, 2, 3, 4}, rkey{5, 6, 7, 8};
    int src = 0, dst = 0, offline = -1, paused = -1;
    auto choose = [&](std::string_view hint = {}) {
        return rdma::selectPair(
            planes, local, peer, lkey, rkey, hint,
            [&](int i) { return i == offline ? -1 : int(i == src); },
            [&](int j) { return int(peer[j].name == local[dst].name); },
            [&](int, int j) { return j != paused; },
            [](const auto &a, const auto &b) { return a == b; }, true,
            [] { return 0; });
    };
    // Vary both preferred NICs independently of GPU count and device order.
    for (src = 0; src < static_cast<int>(local.size()); ++src) {
        for (dst = 0; dst < static_cast<int>(local.size()); ++dst) {
            auto p = choose();
            EXPECT(p.local == src && p.peer >= 0);
            EXPECT(planes.allows(local[p.local].name, peer[p.peer].name));
            if (planes.allows(local[src].name, local[dst].name))
                EXPECT(peer[p.peer].name == local[dst].name);
        }
    }
    // The first candidate is a fallback, b is paused, and only c and d tie.
    // Probing and random selection must not advance the round-robin cursor.
    unsigned draws = 0;
    auto tiedPair = [&](bool round_robin, bool probe = false) {
        return rdma::selectPair(
            planes, local, peer, lkey, rkey, "",
            [](int i) { return int(i != 0); }, [](int) { return 1; },
            [](int i, int) { return i != 1; },
            [](const auto &a, const auto &b) { return a == b; }, round_robin,
            [&] { return ++draws; }, probe);
    };
    for (int i = 0; i < 8; ++i) {
        EXPECT(tiedPair(true, true).local >= 0);
        auto p = tiedPair(true);
        EXPECT(p.local == 2 + i % 2);
        EXPECT(peer[p.peer].name == local[p.local].name);
    }
    EXPECT(draws == 0);
    EXPECT(tiedPair(false).local == 3);
    EXPECT(tiedPair(false).local == 2);
    EXPECT(draws == 2);
    src = dst = 0;
    EXPECT(choose("b").local == 1);
    offline = 0;
    EXPECT(choose("a").local == 3);  // preserve target locality
    offline = -1;
    paused = 2;
    EXPECT(choose().peer == 1);
    rkey = {1, 0};  // Only peer c has a valid key.
    auto pair = choose();
    EXPECT(pair.local == 2 && pair.peer == 0);
    lkey = {1};
    EXPECT(choose().local < 0);
    lkey = {0, 0, 0, 0};
    EXPECT(choose().local < 0);
    std::puts("OAM topology and same-plane RDMA checks passed");
}
