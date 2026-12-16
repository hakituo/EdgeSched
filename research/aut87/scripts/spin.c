/* 单线程忙循环。argv[1] 为可选的 CPU 列表，例如 "0,1"。Linux 与 Windows 都按这个列表绑核。 */
#define _GNU_SOURCE
#include <signal.h>
#include <stdlib.h>

#if defined(_WIN32)
#    define WIN32_LEAN_AND_MEAN
#    include <windows.h>
#else
#    include <sched.h>
#    include <unistd.h>
#endif

static volatile sig_atomic_t stop_flag = 0;
static void on_stop(int sig) { (void) sig; stop_flag = 1; }

static void pin_list(const char * spec) {
    if (!spec || !spec[0]) return;
#if defined(_WIN32)
    DWORD_PTR mask = 0;
    const char * p = spec;
    while (*p) {
        char * end = NULL;
        long cpu = strtol(p, &end, 10);
        if (end == p) break;
        if (cpu >= 0 && cpu < (long) (sizeof(DWORD_PTR) * 8)) mask |= ((DWORD_PTR) 1) << cpu;
        p = (*end == ',') ? end + 1 : end;
    }
    if (mask) SetProcessAffinityMask(GetCurrentProcess(), mask);
#else
    cpu_set_t set;
    CPU_ZERO(&set);
    const char * p = spec;
    int any = 0;
    while (*p) {
        char * end = NULL;
        long cpu = strtol(p, &end, 10);
        if (end == p) break;
        if (cpu >= 0 && cpu < CPU_SETSIZE) { CPU_SET((int) cpu, &set); any = 1; }
        p = (*end == ',') ? end + 1 : end;
    }
    if (any) sched_setaffinity(0, sizeof(set), &set);
#endif
}

int main(int argc, char ** argv) {
    signal(SIGTERM, on_stop);
    signal(SIGINT, on_stop);
    if (argc > 1) pin_list(argv[1]);
    volatile double x = 1.0;
    while (!stop_flag) x = x * 1.0000001 + 0.5;
    (void) x;
    return 0;
}
