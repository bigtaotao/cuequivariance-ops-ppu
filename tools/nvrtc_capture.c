/*
 * nvrtc_capture.c — LD_PRELOAD 钩子：拦截 NVRTC，落盘 cuEquivariance 运行时生成的 CUDA 源码
 *
 * 原理：cuequivariance_ops 的 uniform_1d 走 NVRTC 运行时编译（libcue_ops.so 的 NEEDED 里有
 * libnvrtc.so.13）。拦 nvrtcCreateProgram 就能拿到每个 shape 的原厂生成源码 —— 这是拿回
 * JIT 生成器行为的最高性价比手段（比逆 PTX 猜生成规则可靠得多）。
 *
 * 构建:
 *   gcc -shared -fPIC -O2 -o nvrtc_capture.so nvrtc_capture.c -ldl
 * 使用:
 *   LD_PRELOAD=./nvrtc_capture.so NVRTC_DUMP_DIR=./captured \
 *   python your_model_warmup.py
 * 产物:
 *   captured/<序号>_<program_name>.cu
 *   captured/index.tsv        # 序号 / name / 源码长度 / 头文件数
 *
 * 注意：只在 NVIDIA 机器（有 libnvrtc.so.13）上有效；PPU 上对应的是 hgrtc，钩子需改符号名。
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

typedef int nvrtcResult;
typedef void *nvrtcProgram;

typedef nvrtcResult (*fn_create)(nvrtcProgram *, const char *, const char *, int,
                                 const char *const *, const char *const *);

static fn_create real_create = NULL;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static int counter = 0;
static FILE *index_fp = NULL;

static const char *dump_dir(void) {
  const char *d = getenv("NVRTC_DUMP_DIR");
  return d ? d : "./captured";
}

static void sanitize(char *s) {
  for (; *s; ++s) {
    if (*s == '/' || *s == ':' || *s == ' ' || *s == '\\') *s = '_';
  }
}

nvrtcResult nvrtcCreateProgram(nvrtcProgram *prog, const char *src,
                               const char *name, int numHeaders,
                               const char *const *headers,
                               const char *const *includeNames) {
  if (!real_create) real_create = (fn_create)dlsym(RTLD_NEXT, "nvrtcCreateProgram");
  if (!real_create) {
    fprintf(stderr, "[nvrtc_capture] dlsym(nvrtcCreateProgram) failed\n");
    abort();
  }

  if (src) {
    pthread_mutex_lock(&mu);
    int id = counter++;
    if (!index_fp) {
      char p[4096];
      snprintf(p, sizeof p, "%s/index.tsv", dump_dir());
      index_fp = fopen(p, "a");
    }
    char base[512];
    snprintf(base, sizeof base, "%s", name && *name ? name : "unnamed");
    sanitize(base);
    char path[4096];
    snprintf(path, sizeof path, "%s/%04d_%s.cu", dump_dir(), id, base);
    FILE *fp = fopen(path, "w");
    if (fp) {
      fwrite(src, 1, strlen(src), fp);
      fclose(fp);
    }
    if (index_fp) {
      fprintf(index_fp, "%04d\t%s\t%zu\t%d\n", id, base, strlen(src), numHeaders);
      fflush(index_fp);
    }
    fprintf(stderr, "[nvrtc_capture] %s (%zu bytes)\n", path, strlen(src));
    pthread_mutex_unlock(&mu);
  }

  return real_create(prog, src, name, numHeaders, headers, includeNames);
}
