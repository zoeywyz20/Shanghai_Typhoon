// Exact path-dependent SHAP for the numeric scikit-learn regression forest.
// The leaf game is multilinear in feature reveal rates. Integrating its first
// partial derivative along the diagonal gives the ordinary Shapley value.
#include <array>
#include <cstdint>
#include <vector>

namespace {
template <int Q> using Vector = std::array<double, Q>;

template <int Q> struct Branch {
    int node;
    double fraction;
    std::array<Vector<Q>, 2> ratio;
    std::array<Vector<Q>, 2> derivative;
};

template <int Q> struct Node {
    int feature;
    std::uint32_t split_bit;
    std::uint32_t subtree_features;
    double threshold;
    double mean;
    std::array<Branch<Q>, 2> branches;
};

template <int Q> struct Tree {
    std::vector<Node<Q>> nodes;
    const double* quadrature;
    const double* integration_weight;

    void prepare(int index, const std::int64_t* left, const std::int64_t* right,
                 const double* counts, double* path_fraction) {
        auto& node = nodes[index];
        if (left[index] < 0) return;
        const int feature = node.feature;
        const double previous = path_fraction[feature];
        node.split_bit = std::uint32_t{1} << feature;
        node.subtree_features = node.split_bit;
        node.branches[0].node = left[index];
        node.branches[1].node = right[index];
        for (auto& branch : node.branches) {
            branch.fraction = counts[branch.node] / counts[index];
            const double next = branch.fraction * previous;
            for (int q = 0; q < Q; ++q) {
                const double t = quadrature[q];
                const double before = previous * (1 - t) + t;
                const double before_log_derivative = (1 - previous) / before;
                for (int matched = 0; matched < 2; ++matched) {
                    const double after = next * (1 - t) + matched * t;
                    branch.ratio[matched][q] = after / before;
                    branch.derivative[matched][q] = integration_weight[q] * (
                        (matched - next) / after - before_log_derivative);
                }
            }
            path_fraction[feature] = next;
            prepare(branch.node, left, right, counts, path_fraction);
            node.subtree_features |= nodes[branch.node].subtree_features;
        }
        path_fraction[feature] = previous;
    }

    Vector<Q> collect(int index, const double* x, std::uint32_t matched,
                      const Vector<Q>& mass, double* attribution) const {
        const auto& node = nodes[index];
        Vector<Q> total;
        // If every feature below this node already missed its path interval,
        // its reveal factor cancels on each descendant edge. The subtree
        // therefore contributes its cover-weighted mean and no derivative.
        if ((node.subtree_features & matched) == 0) {
            for (int q = 0; q < Q; ++q) total[q] = mass[q] * node.mean;
            return total;
        }

        total.fill(0);
        const bool was_matched = (node.split_bit & matched) != 0;
        const int hot = x[node.feature] > node.threshold;
        for (int side = 0; side < 2; ++side) {
            const auto& branch = node.branches[side];
            Vector<Q> child_mass, child_total;
            if (was_matched) {
                const bool still_matched = side == hot;
                const auto child_match = still_matched ? matched : matched & ~node.split_bit;
                const auto& ratio = branch.ratio[still_matched];
                for (int q = 0; q < Q; ++q) child_mass[q] = mass[q] * ratio[q];
                child_total = collect(branch.node, x, child_match, child_mass, attribution);
                // The logarithmic derivative of the edge ratio telescopes
                // over repeated splits of the same feature on a leaf path.
                const auto& slope = branch.derivative[still_matched];
                double effect = 0;
                for (int q = 0; q < Q; ++q) effect += child_total[q] * slope[q];
                attribution[node.feature] += effect;
            } else {
                for (int q = 0; q < Q; ++q) child_mass[q] = mass[q] * branch.fraction;
                child_total = collect(branch.node, x, matched, child_mass, attribution);
            }
            for (int q = 0; q < Q; ++q) total[q] += child_total[q];
        }
        return total;
    }
};

template <int Q> void add_tree(int node_count, const std::int64_t* left,
                              const std::int64_t* right, const std::int64_t* features,
                              const double* thresholds, const double* counts,
                              const double* values, double weight, int rows, int columns,
                              const double* x, double* shap, const double* quadrature,
                              const double* integration_weight, int threads) {
    Tree<Q> tree{std::vector<Node<Q>>(node_count), quadrature, integration_weight};
    for (int i = 0; i < node_count; ++i) {
        tree.nodes[i].feature = features[i];
        tree.nodes[i].threshold = thresholds[i];
        tree.nodes[i].mean = values[i] * weight;
    }
    std::array<double, 32> path_fraction;
    path_fraction.fill(1);
    tree.prepare(0, left, right, counts, path_fraction.data());
    Vector<Q> root_mass;
    root_mass.fill(1);
    const auto start_mask = tree.nodes[0].subtree_features;
    #pragma omp parallel for schedule(guided, 64) num_threads(threads)
    for (int row = 0; row < rows; ++row) {
        const auto position = static_cast<std::int64_t>(row) * columns;
        tree.collect(0, x + position, start_mask, root_mass, shap + position);
    }
}
}  // namespace

extern "C" void heva_rf_tree_shap(int node_count, const std::int64_t* left,
                                 const std::int64_t* right, const std::int64_t* features,
                                 const double* thresholds, const double* counts,
                                 const double* values, double weight, int rows, int columns,
                                 const double* x, double* shap, const double* quadrature,
                                 const double* integration_weight, int threads) {
    if (columns <= 4) {
        add_tree<2>(node_count, left, right, features, thresholds, counts, values,
                    weight, rows, columns, x, shap, quadrature, integration_weight, threads);
    } else {
        add_tree<9>(node_count, left, right, features, thresholds, counts, values,
                    weight, rows, columns, x, shap, quadrature, integration_weight, threads);
    }
}
