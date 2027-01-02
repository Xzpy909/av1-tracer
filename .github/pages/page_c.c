/* Times dav1d or rav1d for single frames, with a new decoder for each: page_c ROUNDS THREADS FILE.ivf...
   Prints the lowest time and the median in ms. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "dav1d/dav1d.h"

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
        qsort(times, rounds, sizeof *times, compare);
        const char *name = strrchr(arguments[i], '/');
        printf("%-16s %d threads %7.2f %7.2f  (%lu)\n", name ? name + 1 : arguments[i], threads, times[0], times[rounds / 2], sum);
        free(times);
    }
}
