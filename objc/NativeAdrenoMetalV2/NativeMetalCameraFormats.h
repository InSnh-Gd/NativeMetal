// The names CMCapture gives its intermediate buffers are Apple's compressed formats: a level ('&' lossless, '-', '/' and
// '|' lossy) before the short name of a format ('|xv0' is a lossy 'p420'). CoreVideo knows none of them on this device, so
// the pools fail with -6680. Boot argument cam-format-alias=1 registers them in the capture processes through
// CVPixelFormatDescriptionRegisterDescriptionWithPixelFormatType with the description of the plain format: CMCapture
// keeps its choice and the buffer is linear memory. The drivers read the name as the plain format (here plainFormat, in the
// kernel FormatAlias.h of the device). '&BGA' and '&RhA' are left out: scanout uses these names for UBWC surfaces.
#pragma once

#include <CoreFoundation/CoreFoundation.h>
#include <cstdint>
#include <dlfcn.h>
#include <initializer_list>
#include <stdlib.h>
#include <string.h>

namespace nm_v2_camera_formats {

constexpr uint32_t code(const char (&s)[5]) {
    return uint32_t(uint8_t(s[0])) << 24 | uint32_t(uint8_t(s[1])) << 16 | uint32_t(uint8_t(s[2])) << 8 | uint8_t(s[3]);
}
constexpr struct { uint32_t name, plain; bool lossless; } kFormats[] = {
    {code(" 8f0"), code("420f"), true}, {code(" 8v0"), code("420v"), true}, {code(" 8f2"), code("422f"), true},
    {code(" 8v2"), code("422v"), true}, {code(" 8f4"), code("444f"), true}, {code(" 8v4"), code("444v"), true},
    {code(" xf0"), code("pf20"), true}, {code(" xv0"), code("p420"), true}, {code(" xf2"), code("pf22"), true},
    {code(" xv2"), code("p422"), true}, {code(" xf4"), code("pf44"), true}, {code(" xv4"), code("p444"), true},
    {code(" hf0"), code("hf20"), true}, {code(" L0h"), code("L00h"), true}, {code(" BGA"), code("BGRA"), false},
    {code(" RhA"), code("RGhA"), false},
};

// The plain format whose layout a surface of this format has.
constexpr uint32_t plainFormat(uint32_t format) {
    const uint32_t level = format >> 24;
    if (level != '&' && level != '-' && level != '/' && level != '|') return format;
    for (const auto &f : kFormats) {
        if ((f.name & 0xffffffu) == (format & 0xffffffu) && (f.lossless || level != '&')) return f.plain;
    }
    return format;
}

// Returns the number of names registered, 0 in other processes, negative without CoreVideo.
inline int registerNames() {
    if (strcmp(getprogname(), "cameracaptured") != 0 && strcmp(getprogname(), "deferredmediad") != 0) return 0;
    const auto create = reinterpret_cast<CFDictionaryRef (*)(CFAllocatorRef, uint32_t)>(
        dlsym(RTLD_DEFAULT, "CVPixelFormatDescriptionCreateWithPixelFormatType"));
    const auto put = reinterpret_cast<void (*)(CFDictionaryRef, uint32_t)>(
        dlsym(RTLD_DEFAULT, "CVPixelFormatDescriptionRegisterDescriptionWithPixelFormatType"));
    const auto key = static_cast<const CFStringRef *>(dlsym(RTLD_DEFAULT, "kCVPixelFormatConstant"));
    if (!create || !put || !key) return -1;
    int count = 0;
    for (const auto &f : kFormats) {
        CFDictionaryRef plain = create(kCFAllocatorDefault, f.plain);
        if (!plain) continue;
        for (const char level : {'&', '-', '/', '|'}) {
            const uint32_t name = (f.name & 0xffffffu) | uint32_t(level) << 24;
            if (level == '&' && !f.lossless) continue;
            if (CFDictionaryRef known = create(kCFAllocatorDefault, name)) {
                CFRelease(known);
                continue;
            }
            CFMutableDictionaryRef copy = CFDictionaryCreateMutableCopy(kCFAllocatorDefault, 0, plain);
            CFNumberRef number = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt32Type, &name);
            CFDictionarySetValue(copy, *key, number);
            put(copy, name);
            CFRelease(number);
            CFRelease(copy);
            ++count;
        }
        CFRelease(plain);
    }
    return count;
}

} // namespace nm_v2_camera_formats
