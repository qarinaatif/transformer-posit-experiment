#pragma once

#include "experiment_config.h"
#include "gpt_model.h"
#include "numeric_types.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace optimizer_detail {

// Strict T pairwise summation of scaled squared entries (val * inv_scale)^2
template <typename T>
inline T pairwise_sum_sq_scaled(
    const T* data,
    std::size_t count,
    const T& inv_scale
) {
    if (count == 0) {
        return T(0);
    }
    if (count == 1) {
        const T s = data[0] * inv_scale;
        return s * s;
    }
    if (count == 2) {
        const T s0 = data[0] * inv_scale;
        const T s1 = data[1] * inv_scale;
        return s0 * s0 + s1 * s1;
    }
    const std::size_t mid = count / 2;
    return pairwise_sum_sq_scaled(data, mid, inv_scale) +
           pairwise_sum_sq_scaled(data + mid, count - mid, inv_scale);
}

template <typename T>
inline T pairwise_sum_sq_plain(const T* data, std::size_t count) {
    if (count == 0) {
        return T(0);
    }
    if (count == 1) {
        return data[0] * data[0];
    }
    if (count == 2) {
        return data[0] * data[0] + data[1] * data[1];
    }
    const std::size_t mid = count / 2;
    return pairwise_sum_sq_plain(data, mid) +
           pairwise_sum_sq_plain(data + mid, count - mid);
}

} // namespace optimizer_detail

struct OptimizerStepStats {
    std::size_t step = 0;
    double pre_clip_grad_norm = 0.0;
    double post_clip_grad_norm = 0.0;
    bool clipped = false;
    double param_update_l2 = 0.0;
    std::size_t v_underflow_zeros = 0; // non-zero grad where (1-beta2)*g^2 == 0
    std::size_t zero_step_updates = 0; // non-zero grad where step_val == 0
    std::size_t non_finite_grads = 0;
    std::size_t non_finite_params = 0;
};

// Strict T AdamW Optimizer (Loshchilov & Hutter, 2019):
// All optimizer states (m, v), bias-correction powers (beta1^t, beta2^t),
// global gradient clipping, weight decay, and parameter updates execute
// strictly in type T. No hidden double accumulators or master weights.
template <typename T>
class AdamW {
private:
    T lr_;
    T beta1_;
    T beta2_;
    T eps_;
    T weight_decay_;
    T grad_clip_norm_;

    std::size_t step_count_ = 0;
    T beta1_pow_ = T(1);
    T beta2_pow_ = T(1);

    std::vector<std::vector<T>> m_;
    std::vector<std::vector<T>> v_;
    bool initialized_ = false;

public:
    AdamW(
        double lr = experiment_config::LEARNING_RATE,
        double beta1 = experiment_config::ADAM_BETA1,
        double beta2 = experiment_config::ADAM_BETA2,
        double eps = experiment_config::ADAM_EPSILON,
        double weight_decay = experiment_config::WEIGHT_DECAY,
        double grad_clip_norm = experiment_config::GRAD_CLIP_NORM
    )
        : lr_(T(lr)),
          beta1_(T(beta1)),
          beta2_(T(beta2)),
          eps_(T(eps)),
          weight_decay_(T(weight_decay)),
          grad_clip_norm_(T(grad_clip_norm)) {

        if (!(eps_ > T(0))) {
            throw std::invalid_argument("AdamW epsilon must be positive in T");
        }
        if (!(lr_ > T(0))) {
            throw std::invalid_argument("AdamW learning rate must be positive in T");
        }
        if (!(beta1_ >= T(0) && beta1_ < T(1))) {
            throw std::invalid_argument("AdamW beta1 must be in [0, 1) in T");
        }
        if (!(beta2_ >= T(0) && beta2_ < T(1))) {
            throw std::invalid_argument("AdamW beta2 must be in [0, 1) in T");
        }
    }

    void init_state(GPTModel<T>& model, GPTGrads<T>& grads) {
        m_.clear();
        v_.clear();
        model.for_each_param_group(
            grads,
            [&](std::vector<T>& p, std::vector<T>&, bool) {
                m_.emplace_back(p.size(), T(0));
                v_.emplace_back(p.size(), T(0));
            }
        );
        initialized_ = true;
    }

    OptimizerStepStats step(GPTModel<T>& model, GPTGrads<T>& grads) {
        if (!initialized_) {
            init_state(model, grads);
        }

        OptimizerStepStats stats;
        ++step_count_;
        stats.step = step_count_;

        // 1. Inspect gradients and compute max |g| strictly in T
        T max_abs_g = T(0);
        using std::abs;
        using std::sqrt;

        model.for_each_param_group(
            grads,
            [&](std::vector<T>&, std::vector<T>& g, bool) {
                for (const T& val : g) {
                    if (!numeric_utils::is_finite(val)) {
                        ++stats.non_finite_grads;
                        continue;
                    }
                    const T a = abs(val);
                    if (a > max_abs_g) {
                        max_abs_g = a;
                    }
                }
            }
        );

        // 2. Global gradient L2 norm strictly in T (scaled by 1/max_abs_g to prevent overflow)
        T pre_norm = T(0);
        if (max_abs_g > T(0)) {
            const T inv_max = T(1) / max_abs_g;
            std::vector<T> group_sq_sums;
            model.for_each_param_group(
                grads,
                [&](std::vector<T>&, std::vector<T>& g, bool) {
                    group_sq_sums.push_back(
                        optimizer_detail::pairwise_sum_sq_scaled(
                            g.data(), g.size(), inv_max
                        )
                    );
                }
            );
            T total_scaled_sq = T(0);
            for (const T& gs : group_sq_sums) {
                total_scaled_sq += gs;
            }
            pre_norm = max_abs_g * sqrt(total_scaled_sq);
        }

        stats.pre_clip_grad_norm =
            numeric_utils::to_double_for_logging(pre_norm);

        // 3. Apply global gradient norm clipping strictly in T
        T post_norm = pre_norm;
        if (grad_clip_norm_ > T(0) && pre_norm > grad_clip_norm_) {
            const T clip_scale = grad_clip_norm_ / pre_norm;
            model.for_each_param_group(
                grads,
                [&](std::vector<T>&, std::vector<T>& g, bool) {
                    for (T& val : g) {
                        val = val * clip_scale;
                    }
                }
            );
            post_norm = grad_clip_norm_;
            stats.clipped = true;
        }
        stats.post_clip_grad_norm =
            numeric_utils::to_double_for_logging(post_norm);

        // 4. Update bias-correction powers strictly in T
        beta1_pow_ = beta1_pow_ * beta1_;
        beta2_pow_ = beta2_pow_ * beta2_;
        const T one_minus_b1_pow = T(1) - beta1_pow_;
        const T one_minus_b2_pow = T(1) - beta2_pow_;
        const T one_minus_b1 = T(1) - beta1_;
        const T one_minus_b2 = T(1) - beta2_;
        const T decay_factor = T(1) - lr_ * weight_decay_;

        // 5. AdamW parameter update strictly in T
        std::size_t group_idx = 0;
        double update_sq_sum_logging = 0.0;

        model.for_each_param_group(
            grads,
            [&](std::vector<T>& p, std::vector<T>& g, bool apply_wd) {
                std::vector<T>& m_vec = m_[group_idx];
                std::vector<T>& v_vec = v_[group_idx];
                ++group_idx;

                for (std::size_t i = 0; i < p.size(); ++i) {
                    const T grad_val = g[i];
                    if (!numeric_utils::is_finite(grad_val)) {
                        continue;
                    }

                    const T m_new = beta1_ * m_vec[i] + one_minus_b1 * grad_val;
                    const T v_upd = one_minus_b2 * (grad_val * grad_val);
                    if (!(grad_val == T(0)) && v_upd == T(0)) {
                        ++stats.v_underflow_zeros;
                    }
                    const T v_new = beta2_ * v_vec[i] + v_upd;

                    m_vec[i] = m_new;
                    v_vec[i] = v_new;

                    const T m_hat = m_new / one_minus_b1_pow;
                    const T v_hat = v_new / one_minus_b2_pow;
                    const T step_val = lr_ * (m_hat / (sqrt(v_hat) + eps_));

                    if (!(grad_val == T(0)) && step_val == T(0)) {
                        ++stats.zero_step_updates;
                    }

                    const T p_old = p[i];
                    const T p_decayed = apply_wd ? (p_old * decay_factor) : p_old;
                    const T p_new = p_decayed - step_val;
                    p[i] = p_new;

                    if (!numeric_utils::is_finite(p_new)) {
                        ++stats.non_finite_params;
                    } else {
                        const double delta =
                            numeric_utils::to_double_for_logging(p_new) -
                            numeric_utils::to_double_for_logging(p_old);
                        update_sq_sum_logging += delta * delta;
                    }
                }
            }
        );

        stats.param_update_l2 = std::sqrt(update_sq_sum_logging);
        return stats;
    }

    std::size_t step_count() const { return step_count_; }
    T lr() const { return lr_; }
    T eps() const { return eps_; }
};
