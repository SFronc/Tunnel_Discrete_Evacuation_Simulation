#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <vector>
#include <cmath>

namespace py = pybind11;

// smoke: 2D array (H, W)
// fires: 2D array (NF, 2) -> (x, y)
// vents: 2D array (NV, 4) -> (x, y, capacity, radius)
void update_smoke_cpp(
    py::array_t<float, py::array::c_style | py::array::forcecast> smoke,
    py::array_t<float, py::array::c_style | py::array::forcecast> fires,
    py::array_t<float, py::array::c_style | py::array::forcecast> vents,
    float dt,
    float diff_coeff,
    float decay,
    float source_strength,
    float grid_res,
    float wind_vx,
    float wind_vy
) {
    // zwolnij GIL na czas ciężkich pętli
    py::gil_scoped_release release;

    auto s = smoke.mutable_unchecked<2>();
    auto f = fires.unchecked<2>();  // shape (NF, 2)
    auto v = vents.unchecked<2>();  // shape (NV, 4)

    const int H = static_cast<int>(s.shape(0));
    const int W = static_cast<int>(s.shape(1));

    std::vector<float> new_data(H * W, 0.0f);

    auto idx = [W](int y, int x) { return y * W + x; };

    const float dx = grid_res;
    const float dy = grid_res;

    // --- 1. dodanie dymu z ognia ---
    if (f.ndim() == 2) {
        const int NF = static_cast<int>(f.shape(0));
        for (int i = 0; i < NF; ++i) {
            float fx = f(i, 0);
            float fy = f(i, 1);

            int gx = static_cast<int>(fx / dx);
            int gy = static_cast<int>(fy / dy);

            for (int oy = -1; oy <= 1; ++oy) {
                for (int ox = -1; ox <= 1; ++ox) {
                    int x = gx + ox;
                    int y = gy + oy;
                    if (0 <= x && x < W && 0 <= y && y < H) {
                        s(y, x) += source_strength * dt;
                    }
                }
            }
        }
    }

    // --- 2. usuwanie dymu przez oddymiacze ---
    if (v.ndim() == 2) {
        const int NV = static_cast<int>(v.shape(0));
        for (int i = 0; i < NV; ++i) {
            float vx_pos   = v(i, 0);
            float vy_pos   = v(i, 1);
            float capacity = v(i, 2);
            float radius   = v(i, 3);

            int gx = static_cast<int>(vx_pos / dx);
            int gy = static_cast<int>(vy_pos / dy);
            int r_cells = static_cast<int>(radius / dx) + 1;

            for (int oy = -r_cells; oy <= r_cells; ++oy) {
                int y = gy + oy;
                if (y < 0 || y >= H) continue;
                float cy = (y + 0.5f) * dy;

                for (int ox = -r_cells; ox <= r_cells; ++ox) {
                    int x = gx + ox;
                    if (x < 0 || x >= W) continue;
                    float cx = (x + 0.5f) * dx;

                    float dx_pos = cx - vx_pos;
                    float dy_pos = cy - vy_pos;
                    float dist = std::sqrt(dx_pos*dx_pos + dy_pos*dy_pos);
                    if (dist > radius) continue;

                    float weight = std::max(0.0f, 1.0f - dist / radius);
                    float remove = capacity * weight * dt;
                    float val = s(y, x) - remove;
                    if (val < 0.0f) val = 0.0f;
                    s(y, x) = val;
                }
            }
        }
    }

    // --- 3. dyfuzja + adwekcja ---
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float c = s(y, x);

            // Laplacjan (5-punktowy)
            float c_left  = (x > 0     ? s(y, x - 1) : c);
            float c_right = (x < W - 1 ? s(y, x + 1) : c);
            float c_up    = (y > 0     ? s(y - 1, x) : c);
            float c_down  = (y < H - 1 ? s(y + 1, x) : c);

            float lap = (c_left + c_right + c_up + c_down - 4.0f * c);
            float diff_term = diff_coeff * lap / (dx * dy);

            float adv_term = 0.0f;

            // adwekcja w X (jak w Twoim kodzie Pythonowym)
            if (wind_vx != 0.0f) {
                if (wind_vx > 0.0f && x > 0) {
                    adv_term -= wind_vx * (c - c_left) / dx;
                } else if (wind_vx < 0.0f && x < W - 1) {
                    adv_term -= wind_vx * (c_right - c) / dx;
                }
            }

            // jeśli chcesz, możesz dodać analogiczną adwekcję w Y z wind_vy

            float c_new = c + dt * (diff_term + adv_term - decay * c);
            if (c_new < 0.0f) c_new = 0.0f;
            new_data[idx(y, x)] = c_new;
        }
    }

    // --- 4. przepisanie new_data do smoke ---
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            s(y, x) = new_data[idx(y, x)];
        }
    }
}


PYBIND11_MODULE(smoke_ext, m) {
    m.def("update_smoke_cpp", &update_smoke_cpp, "Update smoke grid in C++");
}
