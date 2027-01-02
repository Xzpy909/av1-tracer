/* Times dav1d or rav1d for single frames, with a new decoder for each: page_c ROUNDS THREADS FILE.ivf...
   Prints the lowest time and the median in ms. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "dav1d/dav1d.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/resource.h>
#endif

/* The time that all threads have spent so far in ms, in the system and in total. */
static void processor(double *times) {
#ifdef _WIN32
    FILETIME start, end, system, user;
    GetProcessTimes(GetCurrentProcess(), &start, &end, &system, &user);
    times[0] = (((unsigned long long)system.dwHighDateTime << 32) + system.dwLowDateTime) / 1e4;
    times[1] = times[0] + (((unsigned long long)user.dwHighDateTime << 32) + user.dwLowDateTime) / 1e4;
#else
    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);
    times[0] = usage.ru_stime.tv_sec * 1000.0 + usage.ru_stime.tv_usec / 1000.0;
    times[1] = times[0] + usage.ru_utime.tv_sec * 1000.0 + usage.ru_utime.tv_usec / 1000.0;
#endif
}

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000.0 + t.tv_nsec / 1e6;
}

static int compare(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(int count, char **arguments) {
    int rounds = atoi(arguments[1]), threads = atoi(arguments[2]);
    for (int i = 3; i < count; i++) {
        FILE *file = fopen(arguments[i], "rb");
        static unsigned char bytes[64 << 20];
        size_t length = fread(bytes, 1, sizeof bytes, file);
        fclose(file);
        size_t size = bytes[32] | bytes[33] << 8 | bytes[34] << 16 | (size_t)bytes[35] << 24;
        if (length < 44 + size) return 1;
        double *times = malloc(rounds * sizeof *times);
        unsigned long sum = 0;
        double before[2], after[2];
        processor(before);
        for (int round = 0; round < rounds; round++) {
            double start = now();
            Dav1dSettings settings;
            dav1d_default_settings(&settings);
            settings.n_threads = threads;
            settings.max_frame_delay = 1;
            Dav1dContext *context;
            if (dav1d_open(&context, &settings)) return 2;
            Dav1dData data = { 0 };
            memcpy(dav1d_data_create(&data, size), bytes + 44, size);
            if (dav1d_send_data(context, &data)) return 3;
            Dav1dPicture picture = { 0 };
            int result;
            while ((result = dav1d_get_picture(context, &picture)) == DAV1D_ERR(EAGAIN)) {}
            if (result) return 4;
            sum += ((unsigned char *)picture.data[0])[0] + picture.p.w;
            dav1d_picture_unref(&picture);
            dav1d_close(&context);
            times[round] = now() - start;
        }
        processor(after);
        qsort(times, rounds, sizeof *times, compare);
        const char *name = strrchr(arguments[i], '/');
        printf("%-20s %d threads:  dav1d %7.2f %7.2f (all %6.1f, system %5.1f)  (%lu)\n", name ? name + 1 : arguments[i],
            threads, times[0], times[rounds / 2], (after[1] - before[1]) / rounds, (after[0] - before[0]) / rounds, sum);
        free(times);
    }
}
