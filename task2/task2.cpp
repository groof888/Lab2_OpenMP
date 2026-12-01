
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <utility>
#include <vector>
#include <omp.h>

using namespace std;

struct Point {
    double x;
    double y;
};

using Hull = vector<Point>;

const long double EPS = 1e-18L;

const size_t TASK_THRESHOLD = 16384;
const int MAX_TASK_DEPTH = 8;


bool pointLess(const Point& a, const Point& b) {
    if (a.x != b.x) {
        return a.x < b.x;
    }

    return a.y < b.y;
}


bool pointEqual(const Point& a, const Point& b) {
    return a.x == b.x && a.y == b.y;
}

long double cross(
    const Point& a,
    const Point& b,
    const Point& c
) {
    return
        (static_cast<long double>(b.x) - a.x) *
        (static_cast<long double>(c.y) - a.y)
        -
        (static_cast<long double>(b.y) - a.y) *
        (static_cast<long double>(c.x) - a.x);
}


long double distanceSquared(
    const Point& a,
    const Point& b
) {
    long double dx = static_cast<long double>(a.x) - b.x;
    long double dy = static_cast<long double>(a.y) - b.y;

    return dx * dx + dy * dy;
}
bool fartherFrom(
    const Point& candidate,
    const Point& current,
    const Point& opposite
) {
    return distanceSquared(candidate, opposite) >
           distanceSquared(current, opposite) + EPS;
}

Hull monotonicHull(Hull points) {

    if (points.size() <= 1) {
        return points;
    }

    sort(points.begin(), points.end(), pointLess);

    points.erase(
        unique(points.begin(), points.end(), pointEqual),
        points.end()
    );

    if (points.size() <= 1) {
        return points;
    }

    Hull lower;

    for (const Point& p : points) {

        while (
            lower.size() >= 2 &&
            cross(lower[lower.size() - 2], lower.back(), p) <= 0.0L
        ) {
            lower.pop_back();
        }

        lower.push_back(p);
    }

    Hull upper;

    for (auto it = points.rbegin(); it != points.rend(); ++it) {

        while (
            upper.size() >= 2 &&
            cross(upper[upper.size() - 2], upper.back(), *it) <= 0.0L
        ) {
            upper.pop_back();
        }

        upper.push_back(*it);
    }

    lower.pop_back();
    upper.pop_back();

    lower.insert(
        lower.end(),
        upper.begin(),
        upper.end()
    );

    return lower;
}

bool isUpperSupport(
    const Hull& left,
    const Hull& right,
    size_t i,
    size_t j
) {
    const Point& a = left[i];
    const Point& b = right[j];

    for (const Point& p : left) {
        if (cross(a, b, p) > EPS) {
            return false;
        }
    }

    for (const Point& p : right) {
        if (cross(a, b, p) > EPS) {
            return false;
        }
    }

    return true;
}


bool isLowerSupport(
    const Hull& left,
    const Hull& right,
    size_t i,
    size_t j
) {
    const Point& a = left[i];
    const Point& b = right[j];

    for (const Point& p : left) {
        if (cross(a, b, p) < -EPS) {
            return false;
        }
    }

    for (const Point& p : right) {
        if (cross(a, b, p) < -EPS) {
            return false;
        }
    }

    return true;
}

bool findUpperTangent(
    const Hull& left,
    const Hull& right,
    size_t& i,
    size_t& j
) {
    const size_t nl = left.size();
    const size_t nr = right.size();

    i = 0;

    for (size_t k = 1; k < nl; ++k) {

        if (
            left[k].x > left[i].x ||
            (left[k].x == left[i].x && left[k].y > left[i].y)
        ) {
            i = k;
        }
    }

    j = 0;

    for (size_t k = 1; k < nr; ++k) {

        if (
            right[k].x < right[j].x ||
            (right[k].x == right[j].x && right[k].y > right[j].y)
        ) {
            j = k;
        }
    }

    const size_t limit = 4 * (nl + nr) + 10;

    for (size_t step = 0; step < limit; ++step) {

        bool changed = false;

        // Двигаемся против часовой стрелки по левой оболочке.
        size_t ni = (i + 1) % nl;

        long double o = cross(left[i], right[j], left[ni]);

        if (
            o > EPS ||
            (std::abs(o) <= EPS &&
             fartherFrom(left[ni], left[i], right[j]))
        ) {
            i = ni;
            changed = true;
        }

        size_t pj = (j + nr - 1) % nr;

        o = cross(left[i], right[j], right[pj]);

        if (
            o > EPS ||
            (std::abs(o) <= EPS &&
             fartherFrom(right[pj], right[j], left[i]))
        ) {
            j = pj;
            changed = true;
        }

        if (!changed) {
            return isUpperSupport(left, right, i, j);
        }
    }

    return false;
}

bool findLowerTangent(
    const Hull& left,
    const Hull& right,
    size_t& i,
    size_t& j
) {
    const size_t nl = left.size();
    const size_t nr = right.size();

    i = 0;

    for (size_t k = 1; k < nl; ++k) {

        if (
            left[k].x > left[i].x ||
            (left[k].x == left[i].x && left[k].y < left[i].y)
        ) {
            i = k;
        }
    }

    j = 0;

    for (size_t k = 1; k < nr; ++k) {

        if (
            right[k].x < right[j].x ||
            (right[k].x == right[j].x && right[k].y < right[j].y)
        ) {
            j = k;
        }
    }

    const size_t limit = 4 * (nl + nr) + 10;

    for (size_t step = 0; step < limit; ++step) {

        bool changed = false;

        size_t pi = (i + nl - 1) % nl;

        long double o = cross(left[i], right[j], left[pi]);

        if (
            o < -EPS ||
            (std::abs(o) <= EPS &&
             fartherFrom(left[pi], left[i], right[j]))
        ) {
            i = pi;
            changed = true;
        }

        size_t nj = (j + 1) % nr;

        o = cross(left[i], right[j], right[nj]);

        if (
            o < -EPS ||
            (std::abs(o) <= EPS &&
             fartherFrom(right[nj], right[j], left[i]))
        ) {
            j = nj;
            changed = true;
        }

        if (!changed) {
            return isLowerSupport(left, right, i, j);
        }
    }

    return false;
}

void appendCounterClockwiseArc(
    const Hull& source,
    size_t start,
    size_t finish,
    Hull& destination
) {
    size_t i = start;

    destination.push_back(source[i]);

    while (i != finish) {

        i = (i + 1) % source.size();

        destination.push_back(source[i]);
    }
}


Hull mergeHulls(
    const Hull& left,
    const Hull& right
) {
    if (left.empty()) return right;
    if (right.empty()) return left;

    if (left.size() < 3 || right.size() < 3) {

        Hull combined = left;

        combined.insert(
            combined.end(),
            right.begin(),
            right.end()
        );

        return monotonicHull(std::move(combined));
    }

    size_t upperLeft;
    size_t upperRight;

    size_t lowerLeft;
    size_t lowerRight;

    bool upperFound = findUpperTangent(
        left,
        right,
        upperLeft,
        upperRight
    );

    bool lowerFound = findLowerTangent(
        left,
        right,
        lowerLeft,
        lowerRight
    );

    if (!upperFound || !lowerFound) {

        Hull combined = left;

        combined.insert(
            combined.end(),
            right.begin(),
            right.end()
        );

        return monotonicHull(std::move(combined));
    }

    Hull result;

    result.reserve(left.size() + right.size());

    appendCounterClockwiseArc(
        left,
        upperLeft,
        lowerLeft,
        result
    );

    appendCounterClockwiseArc(
        right,
        lowerRight,
        upperRight,
        result
    );

    return result;
}

Hull buildHull(
    const vector<Point>& points,
    size_t begin,
    size_t end,
    bool parallelTasks,
    int depth
) {
    size_t count = end - begin;

    if (count <= 3) {

        Hull small(
            points.begin() + static_cast<ptrdiff_t>(begin),
            points.begin() + static_cast<ptrdiff_t>(end)
        );

        return monotonicHull(std::move(small));
    }

    size_t middle = begin + count / 2;

    Hull leftHull;
    Hull rightHull;

    if (
        parallelTasks &&
        count >= TASK_THRESHOLD &&
        depth < MAX_TASK_DEPTH
    ) {
        const vector<Point>* data = &points;

        #pragma omp task shared(leftHull) firstprivate(data, begin, middle, depth, parallelTasks)
        {
            leftHull = buildHull(
                *data,
                begin,
                middle,
                parallelTasks,
                depth + 1
            );
        }

        #pragma omp task shared(rightHull) firstprivate(data, middle, end, depth, parallelTasks)
        {
            rightHull = buildHull(
                *data,
                middle,
                end,
                parallelTasks,
                depth + 1
            );
        }

        #pragma omp taskwait
    }
    else {

        leftHull = buildHull(
            points,
            begin,
            middle,
            false,
            depth + 1
        );

        rightHull = buildHull(
            points,
            middle,
            end,
            false,
            depth + 1
        );
    }

    return mergeHulls(leftHull, rightHull);
}


int main(int argc, char* argv[]) {

    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    if (argc != 2) {
        cerr << "Usage: ./task2_program <threads>\n";
        return 1;
    }

    char* endPtr = nullptr;

    long requestedLong = strtol(argv[1], &endPtr, 10);

    if (
        endPtr == argv[1] ||
        *endPtr != '\0' ||
        requestedLong < 1 ||
        requestedLong > 1024
    ) {
        cerr << "Error: threads must be a positive integer.\n";
        return 1;
    }

    int requestedThreads = static_cast<int>(requestedLong);


    long long nInput = 0;

    if (!(cin >> nInput) || nInput < 1) {
        cerr << "Error: invalid number of points.\n";
        return 1;
    }

    if (
        static_cast<unsigned long long>(nInput) >
        static_cast<unsigned long long>(
            numeric_limits<size_t>::max()
        )
    ) {
        cerr << "Error: too many points for this platform.\n";
        return 1;
    }


    vector<Point> points;

    points.reserve(static_cast<size_t>(nInput));

    for (long long i = 0; i < nInput; i++) {

        Point p{};

        if (
            !(cin >> p.x >> p.y) ||
            !isfinite(p.x) ||
            !isfinite(p.y)
        ) {
            cerr << "Error: invalid coordinates at point "
                 << i + 1 << ".\n";

            return 1;
        }

        points.push_back(p);
    }


    omp_set_dynamic(0);
    omp_set_num_threads(requestedThreads);
    omp_set_max_active_levels(1);

    int actualThreads = 1;

    Hull hull;

    double start = omp_get_wtime();

    sort(
        points.begin(),
        points.end(),
        pointLess
    );

    points.erase(
        unique(
            points.begin(),
            points.end(),
            pointEqual
        ),
        points.end()
    );


    #pragma omp parallel num_threads(requestedThreads) shared(hull, points, actualThreads)
    {
        #pragma omp single
        {
            actualThreads = omp_get_num_threads();

            hull = buildHull(
                points,
                0,
                points.size(),
                requestedThreads > 1,
                0
            );
        }
    }

    double finish = omp_get_wtime();

    double elapsed = finish - start;

    cout << hull.size() << '\n';

    cout << setprecision(17);

    for (const Point& p : hull) {
        cout << p.x << ' ' << p.y << '\n';
    }

    
    cerr << fixed << setprecision(12)
         << elapsed << ","
         << actualThreads << ","
         << hull.size() << '\n';

    return 0;
}
