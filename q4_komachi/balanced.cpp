// Exact rational meet-in-the-middle on two balanced groups, for N=3,5,7,9.
// Build/run through experiment.py balanced (C++17; GCC or Clang with __int128).
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

using Int = std::int64_t;
using Wide = __int128;
using std::string;
using std::vector;
constexpr Int LIMIT = 1000000000;

// Reduced proper-subtree operands have |p|,q <= 10^9. A root operation therefore
// needs at most 2*10^18 in Int. Squaring or comparing roots fits in signed Wide.
struct Ratio {
    Int p, q;
    bool operator==(Ratio b) const { return p == b.p && q == b.q; }
    bool operator<(Ratio b) const { return Wide(p)*b.q < Wide(b.p)*q; }
    bool below_root() const { return p <= 0 || Wide(p)*p < 2*Wide(q)*q; }
};

struct Hash {
    size_t operator()(Ratio a) const { return std::hash<Int>{}(a.p*1000000007 + a.q); }
};

struct Term {
    Ratio value;
    string text;
};

using Table = vector<vector<Term>>;  // sorted by value within each complexity
struct Witness {
    int cost;
    string text;
};

Ratio apply(Ratio a, Ratio b, char op) {
    switch (op) {
        case '+': return {a.p*b.q + b.p*a.q, a.q*b.q};
        case '-': return {a.p*b.q - b.p*a.q, a.q*b.q};
        case '*': return {a.p*b.p, a.q*b.q};
        case '/': return b.p < 0 ? Ratio{-a.p*b.q, -a.q*b.p} : Ratio{a.p*b.q, a.q*b.p};
    }
    std::abort();
}

string digits(int mask) {
    string s;
    for (int i = 0; i < 9; ++i) if (mask & (1 << i)) s += char('1' + i);
    return s;
}

bool contiguous(int mask) {
    return string("123456789").find(digits(mask)) != string::npos;
}

Table build(int mask, int cap, bool free_order, const vector<Table>& dp) {
    std::unordered_map<Ratio, Witness, Hash> best;
    auto save = [&](Ratio v, int c, const string& expr) {
        auto [it, inserted] = best.try_emplace(v, Witness{c, expr});
        auto& old = it->second;
        if (!inserted && (c < old.cost || (c == old.cost && expr < old.text)))
            old = {c, expr};
    };
    auto add = [&](Ratio v, int c, const string& expr) {
        if (v.q == 0) return;
        Int g = std::gcd(v.p, v.q);
        v = {v.p/g, v.q/g};
        if (v.p < -LIMIT || v.p > LIMIT || v.q > LIMIT) return;
        // Take the unary closure of each *plain* root before deduplication:
        // two ways to write 6 can disagree on whether a final ! is legal.
        if (c < cap && v.q == 1 && v.p >= 3 && v.p <= 10) {
            Int f = 1;
            for (int i = 2; i <= v.p; ++i) f *= i;
            save({f, 1}, c+1, expr+"!");
        }
        save(v, c, expr);
    };
    string s = digits(mask);
    do {
        Int p = std::stoll(s);
        add({p, 1}, 0, s);
        Int q = 1;
        if (cap > 0) for (int i = int(s.size())-1; i >= 0; --i) {
            q *= 10;
            add({p, q}, 1, s.substr(0,i)+"."+s.substr(i));
        }
    } while (free_order && std::next_permutation(s.begin(), s.end()));

    for (int l = (mask-1)&mask; l; l = (l-1)&mask) {
        int r = mask ^ l;
        if (!free_order && (l >= r || !contiguous(l) || !contiguous(r))) continue;
        for (int i = 0; i < cap; ++i) for (int j = 0; i+j < cap; ++j)
            for (const Term& a : dp[l][i]) for (const Term& b : dp[r][j]) {
                for (char op : {'+', '-', '*', '/'}) {
                    if (free_order && l > r && (op == '+' || op == '*')) continue;
                    add(apply(a.value, b.value, op), i+j+1, "("+a.text+op+b.text+")");
                }
            }
    }
    Table table(cap+1);
    for (auto& [value, e] : best)
        table[e.cost].push_back({value, std::move(e.text)});
    for (auto& group : table)
        std::sort(group.begin(), group.end(), [](const Term& a, const Term& b) {
            return a.value < b.value;
        });
    return table;
}

// For each exact cost of the two representative expressions, track the nearest
// result on either side. Prefix matches are monotone on each side separately.
struct Join {
    vector<Term> lower, upper;
    Int tested = 0;
    Int pairs = 0;
    explicit Join(int cap) : lower(2*cap+2), upper(2*cap+2) {}

    void run(const Table& small, const Table& large, bool reverse, bool symmetric) {
        for (int j = 0; j < int(large.size()); ++j) {
            const auto& ys = large[j];
            const int n = int(ys.size());
            if (!n) continue;
            int z = std::lower_bound(ys.begin(), ys.end(), Ratio{0,1},
                [](const Term& t, Ratio v){ return t.value < v; }) - ys.begin();
            int positive = z + int(z < n && ys[z].value.p == 0);
            for (int i = 0; i < int(small.size()); ++i) {
                pairs += Int(small[i].size())*n;
                int cost = i+j+1;
                for (const auto& x : small[i]) for (char op : {'+', '-', '*', '/'}) {
                    if (reverse && symmetric && (op == '+' || op == '*')) continue;
                    if (reverse && op == '/' && x.value.p == 0) continue;
                    auto value = [&](int k) {
                        return reverse ? apply(ys[k].value, x.value, op)
                                       : apply(x.value, ys[k].value, op);
                    };
                    auto search = [&](int lo, int hi) {
                        if (lo == hi) return;
                        bool up = !(value(hi-1) < value(lo));
                        int a = lo, b = hi;
                        while (a < b) {
                            int m = (a+b)/2;
                            if (value(m).below_root() == up) a = m+1;
                            else b = m;
                        }
                        for (int k : {a-1, a}) if (k >= lo && k < hi) {
                            ++tested;
                            Ratio v = value(k);
                            bool below = v.below_root();
                            Term& incumbent = (below ? lower : upper)[cost];
                            if (incumbent.text.empty() || (below ? incumbent.value < v
                                                                  : v < incumbent.value)) {
                                string text = reverse ? "("+ys[k].text+op+x.text+")"
                                                      : "("+x.text+op+ys[k].text+")";
                                incumbent = {v, text};
                            }
                        }
                    };
                    // x/y is monotone on each side of zero, not across it.
                    if (!reverse && op == '/') {
                        search(0, z);
                        search(positive, n);
                    } else search(0, n);
                }
            }
        }
    }
};

int main(int argc, char** argv) {
    if (argc != 4) return 2;
    const int n = std::stoi(argv[1]), cap = std::stoi(argv[2]);
    const bool free_order = string(argv[3]) == "free";
    if (n < 3 || n > 9 || n%2 == 0 || cap < 0 || cap > 9) return 2;
    int full = (1<<n)-1, half = n/2;
    vector<Table> dp(full+1);
    Join join(cap);
    int splits = 0;
    Int retained = 0, peak_terms = 0;
    for (int size = 1; size <= half+1; ++size) {
        for (int mask = 1; mask < full; ++mask) {
            if (__builtin_popcount(mask) != size || (!free_order && !contiguous(mask))) continue;
            int other = full ^ mask;
            if (size > half && !free_order && !contiguous(other)) continue;
            Table table = build(mask, cap, free_order, dp);
            Int count = 0;
            for (const auto& group : table) count += group.size();
            peak_terms = std::max(peak_terms, retained + count);
            if (size <= half) {
                retained += count;
                dp[mask] = std::move(table);
            } else {
                // This large child has just one complement. Discard it after use.
                for (bool reverse : {false, true}) {
                    if (!free_order && reverse != (mask < other)) continue;
                    join.run(dp[other], table, reverse, free_order);
                    ++splits;
                }
            }
        }
    }
    std::cout << "summary " << splits << " " << join.pairs << " "
              << join.tested << " " << peak_terms << "\n";
    for (const auto* side : {&join.lower, &join.upper}) {
        for (int i = 1; i < int(side->size()); ++i) {
            const auto& t = (*side)[i];
            if (!t.text.empty())
                std::cout << i << " " << t.value.p << " " << t.value.q << " " << t.text << "\n";
        }
    }
}
