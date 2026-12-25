/*
 * ak-cap: Lightweight native Windows packet capturer for arknights-live.
 *
 * Dual capture backend (zero Wireshark, zero PowerShell, zero external runtime DLLs):
 *   1. Npcap backend (preferred when wpcap.dll is present; kernel BPF filter, non-promisc first)
 *   2. Windows Native ETW backend (zero-driver fallback via inbox ndiscap.sys /
 *      Microsoft-Windows-NDIS-PacketCapture, with periodic EVENT_TRACE_CONTROL_FLUSH
 *      and O(1) TCP port bitmap filtering — works out-of-the-box without installing Npcap)
 *
 * CLI (compatible with dumpcap flags + native status/log/hotkey/elevation/net-info):
 *   ak-cap -D
 *       List Npcap capture interfaces in UTF-8: "<idx>. <deviceName> (<friendlyName>)"
 *   ak-cap --net-info
 *       Emit UTF-8 JSON with default egress IPv4, admin flag, and active Windows adapters.
 *   ak-cap -i <index|deviceName|etw:all|etw:ifIndex> [-f <bpf>] [--ports <spec>]
 *          [--backend <auto|npcap|etw>] -w <out.pcapng>
 *          [-c <maxPackets>] [-a duration:<seconds>] [--stop-file <path>]
 *          [--status-file <path>] [--log-file <path>] [--tag <tag>]
 *          [--hotkey-file <path>] [--esc-flag-file <path>] [-q]
 *   ak-cap --elevate [--parent-hwnd <hwnd>] <child-args...>
 *       Relaunch self elevated via Win32 ShellExecuteExW("runas") anchored to parent HWND.
 *   ak-cap --is-admin
 *       Print "1" if current process token is elevated Administrator, else "0".
 *   ak-cap --version
 *
 * Build (MinGW-w64 x64, standalone static binary):
 *   gcc -O2 -Wall -Wextra -std=c11 -static -s -o bin/ak-cap.exe native/ak-cap/ak-cap.c \
 *       -liphlpapi -lws2_32 -lshell32 -luser32 -ladvapi32
 */

#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <iphlpapi.h>
#include <windows.h>
#include <tlhelp32.h>
#include <evntrace.h>
#include <evntcons.h>
#include <shellapi.h>
#include <share.h>
#include <fcntl.h>
#include <io.h>
#include <ctype.h>
#include <errno.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>

#ifndef SIO_RCVALL
#define SIO_RCVALL _WSAIOW(IOC_VENDOR, 1)
#endif

#ifndef RCVALL_ON
#define RCVALL_ON 1
#endif

#ifndef MOD_NOREPEAT
#define MOD_NOREPEAT 0x4000
#endif

#ifndef SEE_MASK_NOASYNC
#define SEE_MASK_NOASYNC 0x00000100
#endif

#ifndef LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR
#define LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR 0x00000100
#endif

#ifndef LOAD_LIBRARY_SEARCH_SYSTEM32
#define LOAD_LIBRARY_SEARCH_SYSTEM32 0x00000800
#endif

#ifndef EVENT_TRACE_REAL_TIME_MODE
#define EVENT_TRACE_REAL_TIME_MODE 0x00000100
#endif

#ifndef PROCESS_TRACE_MODE_REAL_TIME
#define PROCESS_TRACE_MODE_REAL_TIME 0x00000100
#endif

#ifndef PROCESS_TRACE_MODE_EVENT_RECORD
#define PROCESS_TRACE_MODE_EVENT_RECORD 0x10000000
#endif

#ifndef TRACE_LEVEL_INFORMATION
#define TRACE_LEVEL_INFORMATION 4
#endif

#ifndef TRACE_LEVEL_VERBOSE
#define TRACE_LEVEL_VERBOSE 5
#endif

#ifndef INVALID_PROCESSTRACE_HANDLE
#define INVALID_PROCESSTRACE_HANDLE ((TRACEHANDLE)(~(ULONG_PTR)0))
#endif

#define AK_CAP_VERSION "0.4.1"

/* Microsoft-Windows-NDIS-PacketCapture: {2ED6006E-4729-4609-B423-3EE7BCD678EF} */
static const GUID GUID_NDIS_PKTCAP = {
    0x2ed6006e, 0x4729, 0x4609, { 0xb4, 0x23, 0x3e, 0xe7, 0xbc, 0xd6, 0x78, 0xef }
};

/* Unique ETW session GUID for Arknights Live */
static const GUID GUID_AK_ETW_SESSION = {
    0x7c3e91a4, 0x4b28, 0x4f91, { 0xa2, 0x15, 0x6d, 0x90, 0x3f, 0x84, 0x21, 0x5b }
};

static const wchar_t *AK_ETW_SESSION_NAME = L"AkLiveNdisCapture";

/* -------------------- Minimal wpcap.dll ABI (Windows x64) -------------------- */

#define PCAP_ERRBUF_SIZE 256
#define PCAP_NETMASK_UNKNOWN 0xffffffffU
#define AK_SNAPLEN 65535

typedef void pcap_t;

typedef struct ak_pcap_if {
    struct ak_pcap_if *next;
    char *name;
    char *description;
    void *addresses;
    uint32_t flags;
} ak_pcap_if_t;

typedef struct ak_pcap_pkthdr {
    struct timeval ts;   /* Windows x64: two 32-bit longs = 8 bytes */
    uint32_t caplen;
    uint32_t len;
} ak_pcap_pkthdr_t;

typedef struct ak_bpf_program {
    unsigned int bf_len;
    void *bf_insns;
} ak_bpf_program_t;

_Static_assert(sizeof(struct timeval) == 8, "Windows struct timeval must be 8 bytes");
_Static_assert(sizeof(ak_pcap_pkthdr_t) == 16, "pcap_pkthdr must be 16 bytes on Windows");

typedef int       (__cdecl *fn_pcap_findalldevs)(ak_pcap_if_t **alldevsp, char *errbuf);
typedef void      (__cdecl *fn_pcap_freealldevs)(ak_pcap_if_t *alldevs);
typedef pcap_t *  (__cdecl *fn_pcap_open_live)(const char *device, int snaplen, int promisc, int to_ms, char *errbuf);
typedef int       (__cdecl *fn_pcap_compile)(pcap_t *p, ak_bpf_program_t *fp, const char *str, int optimize, uint32_t netmask);
typedef int       (__cdecl *fn_pcap_setfilter)(pcap_t *p, ak_bpf_program_t *fp);
typedef void      (__cdecl *fn_pcap_freecode)(ak_bpf_program_t *fp);
typedef int       (__cdecl *fn_pcap_datalink)(pcap_t *p);
typedef int       (__cdecl *fn_pcap_next_ex)(pcap_t *p, ak_pcap_pkthdr_t **pkt_header, const uint8_t **pkt_data);
typedef void      (__cdecl *fn_pcap_breakloop)(pcap_t *p);
typedef void      (__cdecl *fn_pcap_close)(pcap_t *p);
typedef char *    (__cdecl *fn_pcap_geterr)(pcap_t *p);
typedef int       (__cdecl *fn_pcap_setmintocopy)(pcap_t *p, int size);

typedef struct {
    HMODULE dll;
    fn_pcap_findalldevs   findalldevs;
    fn_pcap_freealldevs   freealldevs;
    fn_pcap_open_live     open_live;
    fn_pcap_compile       compile;
    fn_pcap_setfilter     setfilter;
    fn_pcap_freecode      freecode;
    fn_pcap_datalink      datalink;
    fn_pcap_next_ex       next_ex;
    fn_pcap_breakloop     breakloop;
    fn_pcap_close         close;
    fn_pcap_geterr        geterr;
    fn_pcap_setmintocopy  setmintocopy; /* optional */
} wpcap_api_t;

static volatile LONG g_stop_requested = 0;
static CRITICAL_SECTION g_active_handle_lock;
static volatile LONG g_active_handle_lock_ready = 0;
static pcap_t *g_active_handle = NULL;
static wpcap_api_t g_pcap = {0};

static void active_handle_lock_init(void) {
    if (InterlockedCompareExchange(&g_active_handle_lock_ready, 1, 0) == 0) {
        InitializeCriticalSection(&g_active_handle_lock);
        InterlockedExchange(&g_active_handle_lock_ready, 2);
    } else {
        while (InterlockedCompareExchange(&g_active_handle_lock_ready, 2, 2) != 2) {
            Sleep(0);
        }
    }
}

static BOOL WINAPI on_console_ctrl(DWORD ctrl_type) {
    (void)ctrl_type;
    InterlockedExchange(&g_stop_requested, 1);
    if (InterlockedCompareExchange(&g_active_handle_lock_ready, 2, 2) == 2) {
        EnterCriticalSection(&g_active_handle_lock);
        pcap_t *h = g_active_handle;
        if (h && g_pcap.breakloop) {
            g_pcap.breakloop(h);
        }
        LeaveCriticalSection(&g_active_handle_lock);
    }
    return TRUE;
}

static bool file_exists_w(const wchar_t *wpath) {
    if (!wpath || !wpath[0]) return false;
    DWORD attr = GetFileAttributesW(wpath);
    return attr != INVALID_FILE_ATTRIBUTES;
}

static bool is_etw_ndiscap_present(void) {
    wchar_t sysdir[MAX_PATH] = {0};
    wchar_t drv[MAX_PATH + 32] = {0};
    UINT n = GetSystemDirectoryW(sysdir, (UINT)(sizeof(sysdir) / sizeof(sysdir[0])));
    if (n == 0 || n >= (UINT)(sizeof(sysdir) / sizeof(sysdir[0]))) return false;
    swprintf(drv, sizeof(drv) / sizeof(drv[0]), L"%ls\\drivers\\ndiscap.sys", sysdir);
    return file_exists_w(drv);
}

static bool load_wpcap(wpcap_api_t *api, char *err, size_t err_cap) {
    memset(api, 0, sizeof(*api));
    wchar_t sysdir[MAX_PATH] = {0};
    wchar_t npcap_dll[MAX_PATH + 48] = {0};
    UINT n = GetSystemDirectoryW(sysdir, (UINT)(sizeof(sysdir) / sizeof(sysdir[0])));
    if (n > 0 && n < (UINT)(sizeof(sysdir) / sizeof(sysdir[0]))) {
        swprintf(npcap_dll, sizeof(npcap_dll) / sizeof(npcap_dll[0]), L"%ls\\Npcap\\wpcap.dll", sysdir);
        api->dll = LoadLibraryExW(npcap_dll, NULL, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!api->dll && GetLastError() == ERROR_INVALID_PARAMETER) {
            api->dll = LoadLibraryExW(npcap_dll, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
        }
        if (!api->dll) {
            swprintf(npcap_dll, sizeof(npcap_dll) / sizeof(npcap_dll[0]), L"%ls\\wpcap.dll", sysdir);
            api->dll = LoadLibraryExW(npcap_dll, NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
            if (!api->dll && GetLastError() == ERROR_INVALID_PARAMETER) {
                api->dll = LoadLibraryExW(npcap_dll, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
            }
        }
    }
    if (!api->dll) {
        api->dll = LoadLibraryExW(L"wpcap.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
    }
    if (!api->dll) {
        snprintf(err, err_cap, "Npcap (wpcap.dll) not found; please install Npcap from https://npcap.com/");
        return false;
    }

#define LOAD_REQ(field, sym) \
    do { \
        api->field = (fn_##sym)(void *)GetProcAddress(api->dll, #sym); \
        if (!api->field) { \
            snprintf(err, err_cap, "wpcap.dll missing required symbol: %s", #sym); \
            FreeLibrary(api->dll); \
            api->dll = NULL; \
            return false; \
        } \
    } while (0)

    LOAD_REQ(findalldevs, pcap_findalldevs);
    LOAD_REQ(freealldevs, pcap_freealldevs);
    LOAD_REQ(open_live,   pcap_open_live);
    LOAD_REQ(compile,     pcap_compile);
    LOAD_REQ(setfilter,   pcap_setfilter);
    LOAD_REQ(freecode,    pcap_freecode);
    LOAD_REQ(datalink,    pcap_datalink);
    LOAD_REQ(next_ex,     pcap_next_ex);
    LOAD_REQ(breakloop,   pcap_breakloop);
    LOAD_REQ(close,       pcap_close);
    LOAD_REQ(geterr,      pcap_geterr);
#undef LOAD_REQ

    api->setmintocopy = (fn_pcap_setmintocopy)(void *)GetProcAddress(api->dll, "pcap_setmintocopy");
    return true;
}

/* -------------------- UTF-16 / UTF-8 helpers -------------------- */

static char *wide_to_utf8(const wchar_t *w) {
    if (!w) return NULL;
    int len = WideCharToMultiByte(CP_UTF8, 0, w, -1, NULL, 0, NULL, NULL);
    if (len <= 0) return NULL;
    char *out = (char *)malloc((size_t)len);
    if (!out) return NULL;
    WideCharToMultiByte(CP_UTF8, 0, w, -1, out, len, NULL, NULL);
    return out;
}

static wchar_t *utf8_to_wide(const char *s) {
    if (!s) return NULL;
    int len = MultiByteToWideChar(CP_UTF8, 0, s, -1, NULL, 0);
    if (len <= 0) return NULL;
    wchar_t *out = (wchar_t *)malloc((size_t)len * sizeof(wchar_t));
    if (!out) return NULL;
    MultiByteToWideChar(CP_UTF8, 0, s, -1, out, len);
    return out;
}

static char *acp_to_utf8(const char *s) {
    if (!s) return NULL;
    int wlen = MultiByteToWideChar(CP_ACP, 0, s, -1, NULL, 0);
    if (wlen <= 0) return _strdup(s);
    wchar_t *w = (wchar_t *)malloc((size_t)wlen * sizeof(wchar_t));
    if (!w) return _strdup(s);
    MultiByteToWideChar(CP_ACP, 0, s, -1, w, wlen);
    char *u = wide_to_utf8(w);
    free(w);
    return u ? u : _strdup(s);
}

static bool is_process_admin(void) {
    SID_IDENTIFIER_AUTHORITY nt_auth = SECURITY_NT_AUTHORITY;
    PSID admin_group = NULL;
    BOOL is_member = FALSE;
    if (AllocateAndInitializeSid(&nt_auth, 2, SECURITY_BUILTIN_DOMAIN_RID, DOMAIN_ALIAS_RID_ADMINS,
                                 0, 0, 0, 0, 0, 0, &admin_group)) {
        CheckTokenMembership(NULL, admin_group, &is_member);
        FreeSid(admin_group);
    }
    return is_member ? true : false;
}

/* -------------------- Status JSON & Log File Writers -------------------- */

typedef struct {
    wchar_t *status_w;
    wchar_t *log_w;
    const char *tag_u8;
    const char *pcap_u8;
    const char *loopback_kind; /* "npcap" | "raw" | "off" | "primary" */
    char local_proxy[64];      /* e.g. "127.0.0.1:1111" when detected */
    char etw_stats[512];       /* aggregate counters only */
} cap_runtime_t;

static void write_json_escaped(FILE *fp, const char *s) {
    fputc('"', fp);
    if (s) {
        for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
            unsigned char c = *p;
            if (c == '"') fputs("\\\"", fp);
            else if (c == '\\') fputs("\\\\", fp);
            else if (c == '\b') fputs("\\b", fp);
            else if (c == '\f') fputs("\\f", fp);
            else if (c == '\n') fputs("\\n", fp);
            else if (c == '\r') fputs("\\r", fp);
            else if (c == '\t') fputs("\\t", fp);
            else if (c < 0x20) fprintf(fp, "\\u%04x", (unsigned)c);
            else fputc((int)c, fp);
        }
    }
    fputc('"', fp);
}

static void rt_write_log(const cap_runtime_t *rt, const char *fmt, ...) {
    if (!rt || !rt->log_w) return;
    SYSTEMTIME lt;
    GetLocalTime(&lt);
    char msg[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);

    FILE *fp = _wfsopen(rt->log_w, L"ab", _SH_DENYNO);
    if (!fp) return;
    fprintf(fp, "[%02u:%02u:%02u] %s\n", (unsigned)lt.wHour, (unsigned)lt.wMinute, (unsigned)lt.wSecond, msg);
    fflush(fp);
    fclose(fp);
}

static void rt_write_status(const cap_runtime_t *rt, const char *status, const char *detail) {
    if (!rt || !rt->status_w) return;
    SYSTEMTIME st;
    GetSystemTime(&st);
    char ts[64];
    snprintf(ts, sizeof(ts), "%04u-%02u-%02uT%02u:%02u:%02u.%03uZ",
             (unsigned)st.wYear, (unsigned)st.wMonth, (unsigned)st.wDay,
             (unsigned)st.wHour, (unsigned)st.wMinute, (unsigned)st.wSecond,
             (unsigned)st.wMilliseconds);

    size_t slen = wcslen(rt->status_w);
    wchar_t *tmp_w = (wchar_t *)malloc((slen + 16) * sizeof(wchar_t));
    FILE *fp = NULL;
    bool use_tmp = false;
    if (tmp_w) {
        swprintf(tmp_w, slen + 16, L"%ls.tmp", rt->status_w);
        fp = _wfsopen(tmp_w, L"wb", _SH_DENYNO);
        if (fp) use_tmp = true;
    }
    if (!fp) {
        fp = _wfsopen(rt->status_w, L"wb", _SH_DENYNO);
    }
    if (!fp) {
        free(tmp_w);
        return;
    }

    fputs("{\"schemaVersion\":1,\"tag\":", fp);
    write_json_escaped(fp, rt->tag_u8 ? rt->tag_u8 : "");
    fputs(",\"status\":", fp);
    write_json_escaped(fp, status ? status : "unknown");
    fputs(",\"detail\":", fp);
    write_json_escaped(fp, detail ? detail : "");
    fputs(",\"pcap\":", fp);
    if (rt->pcap_u8 && rt->pcap_u8[0]) write_json_escaped(fp, rt->pcap_u8);
    else fputs("null", fp);
    fputs(",\"updatedAt\":", fp);
    write_json_escaped(fp, ts);
    if (rt->loopback_kind && rt->loopback_kind[0]) {
        fputs(",\"loopback\":", fp);
        write_json_escaped(fp, rt->loopback_kind);
    }
    fputs(",\"localProxy\":", fp);
    if (rt->local_proxy[0]) write_json_escaped(fp, rt->local_proxy);
    else fputs("null", fp);
    if (rt->etw_stats[0]) {
        fputs(",\"etwStats\":", fp);
        write_json_escaped(fp, rt->etw_stats);
    }
    fprintf(fp, ",\"supervisorPid\":%lu}", (unsigned long)GetCurrentProcessId());
    fflush(fp);
    fclose(fp);

    if (use_tmp) {
        if (!MoveFileExW(tmp_w, rt->status_w, MOVEFILE_REPLACE_EXISTING)) {
            /* Fallback: overwrite directly if file is transiently read-locked */
            FILE *fp2 = _wfsopen(rt->status_w, L"wb", _SH_DENYNO);
            if (fp2) {
                FILE *src = _wfsopen(tmp_w, L"rb", _SH_DENYNO);
                if (src) {
                    char buf[512];
                    size_t n;
                    while ((n = fread(buf, 1, sizeof(buf), src)) > 0) fwrite(buf, 1, n, fp2);
                    fclose(src);
                }
                fflush(fp2);
                fclose(fp2);
            }
            DeleteFileW(tmp_w);
        }
    }
    free(tmp_w);
}

/* -------------------- Native Network Info (--net-info) -------------------- */

static const char *iftype_to_net_name(DWORD iftype) {
    switch (iftype) {
        case IF_TYPE_ETHERNET_CSMACD: return "Ethernet";
        case IF_TYPE_IEEE80211:       return "Wireless80211";
        case IF_TYPE_PPP:             return "Ppp";
        case IF_TYPE_SOFTWARE_LOOPBACK: return "Loopback";
        case IF_TYPE_TUNNEL:          return "Tunnel";
        case IF_TYPE_GIGABITETHERNET: return "GigabitEthernet";
        case IF_TYPE_FASTETHER:       return "FastEthernetT";
        default:                      return "Other";
    }
}

static void format_ipv4_addr(const struct in_addr *addr, char *out, size_t cap) {
    const uint8_t *b = (const uint8_t *)&addr->s_addr;
    snprintf(out, cap, "%u.%u.%u.%u", (unsigned)b[0], (unsigned)b[1], (unsigned)b[2], (unsigned)b[3]);
}

static void probe_egress_ipv4(char *out, size_t cap) {
    out[0] = '\0';
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) return;
    SOCKET s = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (s != INVALID_SOCKET) {
        struct sockaddr_in dst;
        memset(&dst, 0, sizeof(dst));
        dst.sin_family = AF_INET;
        dst.sin_port = htons(53);
        if (inet_pton(AF_INET, "223.5.5.5", &dst.sin_addr) == 1 &&
            connect(s, (struct sockaddr *)&dst, sizeof(dst)) == 0) {
            struct sockaddr_in local;
            int llen = (int)sizeof(local);
            if (getsockname(s, (struct sockaddr *)&local, &llen) == 0) {
                format_ipv4_addr(&local.sin_addr, out, cap);
            }
        }
        closesocket(s);
    }
    WSACleanup();
}

static int cmd_net_info(void) {
    char egress[64] = {0};
    probe_egress_ipv4(egress, sizeof(egress));
    bool admin = is_process_admin();

    ULONG buf_len = 32768;
    IP_ADAPTER_ADDRESSES *addrs = NULL;
    ULONG ret = ERROR_NOT_ENOUGH_MEMORY;
    for (int attempt = 0; attempt < 3; attempt++) {
        addrs = (IP_ADAPTER_ADDRESSES *)malloc(buf_len);
        if (!addrs) {
            ret = ERROR_NOT_ENOUGH_MEMORY;
            break;
        }
        ret = GetAdaptersAddresses(
            AF_UNSPEC,
            GAA_FLAG_SKIP_ANYCAST | GAA_FLAG_SKIP_MULTICAST | GAA_FLAG_SKIP_DNS_SERVER,
            NULL, addrs, &buf_len);
        if (ret == NO_ERROR) break;
        free(addrs);
        addrs = NULL;
        if (ret != ERROR_BUFFER_OVERFLOW) break;
    }
    if (ret != NO_ERROR || !addrs) {
        fprintf(stderr, "ak-cap: GetAdaptersAddresses failed (win32=%lu)\n", (unsigned long)ret);
        return 1;
    }

    fputs("{\"egress\":", stdout);
    write_json_escaped(stdout, egress);
    fprintf(stdout, ",\"admin\":%s,\"rows\":[", admin ? "true" : "false");

    bool first = true;
    for (IP_ADAPTER_ADDRESSES *cur = addrs; cur; cur = cur->Next) {
        char chosen_ip[64] = {0};
        for (IP_ADAPTER_UNICAST_ADDRESS *ua = cur->FirstUnicastAddress; ua; ua = ua->Next) {
            if (!ua->Address.lpSockaddr || ua->Address.lpSockaddr->sa_family != AF_INET) continue;
            struct sockaddr_in *sin = (struct sockaddr_in *)ua->Address.lpSockaddr;
            char ipbuf[64] = {0};
            format_ipv4_addr(&sin->sin_addr, ipbuf, sizeof(ipbuf));
            if (!chosen_ip[0]) {
                snprintf(chosen_ip, sizeof(chosen_ip), "%s", ipbuf);
            }
            if (egress[0] && strcmp(ipbuf, egress) == 0) {
                snprintf(chosen_ip, sizeof(chosen_ip), "%s", ipbuf);
                break;
            }
        }

        char *name_u8 = cur->FriendlyName ? wide_to_utf8(cur->FriendlyName) : NULL;
        char *desc_u8 = cur->Description ? wide_to_utf8(cur->Description) : NULL;
        bool up = (cur->OperStatus == IfOperStatusUp);

        if (!first) fputc(',', stdout);
        first = false;
        fprintf(stdout, "{\"ifIndex\":%lu,\"name\":", (unsigned long)cur->IfIndex);
        write_json_escaped(stdout, name_u8 ? name_u8 : "");
        fputs(",\"desc\":", stdout);
        write_json_escaped(stdout, desc_u8 ? desc_u8 : "");
        fputs(",\"type\":", stdout);
        write_json_escaped(stdout, iftype_to_net_name(cur->IfType));
        fputs(",\"ip\":", stdout);
        if (chosen_ip[0]) write_json_escaped(stdout, chosen_ip);
        else fputs("null", stdout);
        fprintf(stdout, ",\"up\":%s}", up ? "true" : "false");

        free(name_u8);
        free(desc_u8);
    }

    fputs("]}\n", stdout);
    fflush(stdout);
    free(addrs);
    return 0;
}

/* -------------------- Native Elevated Hotkey Bridge (Event-Driven RegisterHotKey) -------------------- */

enum {
    AK_HK_COUNT = 5,
    AK_HK_ID_BASE = 0x414B
};

typedef struct {
    wchar_t *hotkey_w;
    wchar_t *fg_flag_w;
    wchar_t *esc_flag_w;
    const cap_runtime_t *rt;
    bool enabled;
    bool registered[AK_HK_COUNT];
    bool logged_conflict[AK_HK_COUNT];
    ULONGLONG retry_after[AK_HK_COUNT];
    ULONGLONG last_poll_tick;
} ak_hotkeys_t;

/* 0..3: F8 / F9 / F10 / ` (registered only while game/overlay is foreground via fg-active.flag)
 * 4:    Escape (registered only while overlay modal/drawer/unlock is open via esc-capture.flag) */
static const int AK_VKEYS[AK_HK_COUNT] = { 0x77, 0x78, 0x79, 0xC0, 0x1B };
static const char *AK_VKEY_NAMES[AK_HK_COUNT] = { "F8", "F9", "F10", "`", "Escape" };

static int64_t utc_epoch_ms(void) {
    FILETIME ft;
    GetSystemTimeAsFileTime(&ft);
    uint64_t v = ((uint64_t)ft.dwHighDateTime << 32) | (uint64_t)ft.dwLowDateTime;
    if (v < 116444736000000000ULL) return 0;
    return (int64_t)((v - 116444736000000000ULL) / 10000ULL);
}

static void hotkeys_init(ak_hotkeys_t *hk, const char *hotkey_u8, const char *fg_flag_u8, const char *esc_flag_u8, const cap_runtime_t *rt) {
    memset(hk, 0, sizeof(*hk));
    hk->rt = rt;
    if (!hotkey_u8 || !hotkey_u8[0]) return;
    hk->hotkey_w = utf8_to_wide(hotkey_u8);
    if (!hk->hotkey_w) return;
    if (fg_flag_u8 && fg_flag_u8[0]) {
        hk->fg_flag_w = utf8_to_wide(fg_flag_u8);
    }
    if (esc_flag_u8 && esc_flag_u8[0]) {
        hk->esc_flag_w = utf8_to_wide(esc_flag_u8);
    }
    DeleteFileW(hk->hotkey_w);
    hk->enabled = true;
    hk->last_poll_tick = 0;
}

static void hotkeys_sync_key(ak_hotkeys_t *hk, int idx, bool want, ULONGLONG now_tick) {
    if (want && !hk->registered[idx]) {
        if (hk->retry_after[idx] > 0 && now_tick < hk->retry_after[idx]) {
            return;
        }
        if (RegisterHotKey(NULL, AK_HK_ID_BASE + idx, MOD_NOREPEAT, (UINT)AK_VKEYS[idx])) {
            hk->registered[idx] = true;
            hk->retry_after[idx] = 0;
            hk->logged_conflict[idx] = false;
        } else {
            DWORD err = GetLastError();
            hk->retry_after[idx] = now_tick + 1500ULL;
            if (!hk->logged_conflict[idx]) {
                hk->logged_conflict[idx] = true;
                rt_write_log(hk->rt, "hotkey RegisterHotKey(%s) failed (win32=%lu); will retry with backoff",
                             AK_VKEY_NAMES[idx], (unsigned long)err);
            }
        }
    } else if (!want) {
        hk->retry_after[idx] = 0;
        hk->logged_conflict[idx] = false;
        if (hk->registered[idx]) {
            UnregisterHotKey(NULL, AK_HK_ID_BASE + idx);
            hk->registered[idx] = false;
        }
    }
}

static void hotkeys_poll(ak_hotkeys_t *hk, ULONGLONG now_tick) {
    if (!hk || !hk->enabled) return;
    if (hk->last_poll_tick > 0 && (now_tick - hk->last_poll_tick) < 20ULL) return;
    hk->last_poll_tick = now_tick;

    bool want_fg = hk->fg_flag_w && file_exists_w(hk->fg_flag_w);
    bool want_esc = hk->esc_flag_w && file_exists_w(hk->esc_flag_w);
    for (int i = 0; i < 4; i++) {
        hotkeys_sync_key(hk, i, want_fg, now_tick);
    }
    hotkeys_sync_key(hk, 4, want_esc, now_tick);

    bool fired[AK_HK_COUNT] = { false, false, false, false, false };
    bool any_fired = false;
    MSG msg;
    while (PeekMessageW(&msg, NULL, 0, 0, PM_REMOVE)) {
        if (msg.message == WM_HOTKEY) {
            int idx = (int)msg.wParam - AK_HK_ID_BASE;
            if (idx >= 0 && idx < AK_HK_COUNT && (idx < 4 ? want_fg : want_esc)) {
                fired[idx] = true;
                any_fired = true;
            }
        }
    }
    if (!any_fired) return;

    uint64_t fg = (uint64_t)(uintptr_t)GetForegroundWindow();
    int64_t now_ms = utc_epoch_ms();
    char buf[512];
    size_t used = 0;

    for (int i = 0; i < AK_HK_COUNT; i++) {
        if (fired[i] && used + 96 < sizeof(buf)) {
            int n = snprintf(buf + used, sizeof(buf) - used,
                             "{\"k\":\"%s\",\"fg\":\"%llu\",\"t\":%lld}\n",
                             AK_VKEY_NAMES[i], (unsigned long long)fg, (long long)now_ms);
            if (n > 0 && (size_t)n < sizeof(buf) - used) used += (size_t)n;
        }
    }

    if (used > 0) {
        FILE *fp = _wfsopen(hk->hotkey_w, L"ab", _SH_DENYNO);
        if (fp) {
            fwrite(buf, 1, used, fp);
            fflush(fp);
            fclose(fp);
        }
    }
}

static void hotkeys_cleanup(ak_hotkeys_t *hk) {
    if (!hk) return;
    for (int i = 0; i < AK_HK_COUNT; i++) {
        if (hk->registered[i]) {
            UnregisterHotKey(NULL, AK_HK_ID_BASE + i);
            hk->registered[i] = false;
        }
    }
    if (hk->fg_flag_w) {
        DeleteFileW(hk->fg_flag_w);
        free(hk->fg_flag_w);
        hk->fg_flag_w = NULL;
    }
    if (hk->esc_flag_w) {
        DeleteFileW(hk->esc_flag_w);
        free(hk->esc_flag_w);
        hk->esc_flag_w = NULL;
    }
    if (hk->hotkey_w) {
        DeleteFileW(hk->hotkey_w);
        free(hk->hotkey_w);
        hk->hotkey_w = NULL;
    }
    hk->enabled = false;
}

/* -------------------- Native Win32 UAC Elevation (--elevate) -------------------- */

static bool append_wide(wchar_t **buf, size_t *len, size_t *cap, const wchar_t *src, size_t n) {
    if (*len + n + 1 > *cap) {
        size_t next_cap = (*cap == 0) ? 256 : *cap * 2;
        while (next_cap < *len + n + 1) next_cap *= 2;
        wchar_t *nb = (wchar_t *)realloc(*buf, next_cap * sizeof(wchar_t));
        if (!nb) return false;
        *buf = nb;
        *cap = next_cap;
    }
    memcpy(*buf + *len, src, n * sizeof(wchar_t));
    *len += n;
    (*buf)[*len] = L'\0';
    return true;
}

static bool append_quoted_win_arg(wchar_t **buf, size_t *len, size_t *cap, const wchar_t *arg) {
    if (*len > 0) {
        if (!append_wide(buf, len, cap, L" ", 1)) return false;
    }
    if (!append_wide(buf, len, cap, L"\"", 1)) return false;
    size_t bs = 0;
    for (const wchar_t *p = arg; *p; p++) {
        if (*p == L'\\') {
            bs++;
        } else if (*p == L'"') {
            for (size_t k = 0; k < bs * 2 + 1; k++) {
                if (!append_wide(buf, len, cap, L"\\", 1)) return false;
            }
            if (!append_wide(buf, len, cap, L"\"", 1)) return false;
            bs = 0;
        } else {
            for (size_t k = 0; k < bs; k++) {
                if (!append_wide(buf, len, cap, L"\\", 1)) return false;
            }
            bs = 0;
            if (!append_wide(buf, len, cap, p, 1)) return false;
        }
    }
    for (size_t k = 0; k < bs * 2; k++) {
        if (!append_wide(buf, len, cap, L"\\", 1)) return false;
    }
    return append_wide(buf, len, cap, L"\"", 1);
}

static int cmd_elevate(int wargc, LPWSTR *wargv) {
    wchar_t self_path[MAX_PATH * 4];
    DWORD self_len = GetModuleFileNameW(NULL, self_path, (DWORD)(sizeof(self_path) / sizeof(self_path[0])));
    if (self_len == 0 || self_len >= (DWORD)(sizeof(self_path) / sizeof(self_path[0]))) {
        fprintf(stderr, "ak-cap: GetModuleFileNameW failed (win32=%lu)\n", (unsigned long)GetLastError());
        return 1;
    }

    HWND parent_hwnd = NULL;
    wchar_t *params = NULL;
    size_t plen = 0, pcap = 0;

    for (int i = 1; i < wargc; i++) {
        if (wcscmp(wargv[i], L"--elevate") == 0) {
            continue;
        }
        if (wcscmp(wargv[i], L"--parent-hwnd") == 0 && i + 1 < wargc) {
            const wchar_t *hs = wargv[++i];
            unsigned long long hv = _wcstoui64(hs, NULL, 0);
            HWND cand = (HWND)(uintptr_t)hv;
            if (cand && IsWindow(cand)) {
                parent_hwnd = cand;
            }
            continue;
        }
        if (!append_quoted_win_arg(&params, &plen, &pcap, wargv[i])) {
            free(params);
            fprintf(stderr, "ak-cap: out of memory building elevated args\n");
            return 1;
        }
    }

    SHELLEXECUTEINFOW sei;
    memset(&sei, 0, sizeof(sei));
    sei.cbSize = sizeof(sei);
    sei.fMask = SEE_MASK_FLAG_NO_UI | SEE_MASK_NOASYNC;
    sei.hwnd = parent_hwnd;
    sei.lpVerb = L"runas";
    sei.lpFile = self_path;
    sei.lpParameters = params ? params : L"";
    sei.nShow = SW_HIDE;

    BOOL ok = ShellExecuteExW(&sei);
    DWORD err = ok ? 0 : GetLastError();
    free(params);

    if (ok) {
        return 0;
    }
    if (err == ERROR_CANCELLED) {
        fprintf(stderr, "UAC_CANCELLED\n");
        return (int)ERROR_CANCELLED;
    }

    LPWSTR msg_w = NULL;
    DWORD fm = FormatMessageW(
        FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
        NULL, err, 0, (LPWSTR)&msg_w, 0, NULL);
    if (fm > 0 && msg_w) {
        char *msg_u8 = wide_to_utf8(msg_w);
        LocalFree(msg_w);
        if (msg_u8) {
            for (char *p = msg_u8; *p; p++) {
                if (*p == '\r' || *p == '\n') *p = ' ';
            }
            fprintf(stderr, "%s (win32=%lu)\n", msg_u8, (unsigned long)err);
            free(msg_u8);
            return 1;
        }
    }
    fprintf(stderr, "ShellExecuteExW(runas) failed (win32=%lu)\n", (unsigned long)err);
    return 1;
}

/* -------------------- Windows FriendlyName lookup for -D -------------------- */

typedef struct {
    char *guid;      /* "{XXXXXXXX-...}" */
    char *friendly;  /* UTF-8 e.g. "以太网" */
} adapter_label_t;

typedef struct {
    adapter_label_t *items;
    size_t count;
} adapter_map_t;

static void adapter_map_free(adapter_map_t *m) {
    for (size_t i = 0; i < m->count; i++) {
        free(m->items[i].guid);
        free(m->items[i].friendly);
    }
    free(m->items);
    m->items = NULL;
    m->count = 0;
}

static void adapter_map_load(adapter_map_t *m) {
    memset(m, 0, sizeof(*m));
    ULONG buf_len = 32768;
    IP_ADAPTER_ADDRESSES *addrs = (IP_ADAPTER_ADDRESSES *)malloc(buf_len);
    if (!addrs) return;
    ULONG ret = GetAdaptersAddresses(AF_UNSPEC, GAA_FLAG_SKIP_ANYCAST | GAA_FLAG_SKIP_MULTICAST | GAA_FLAG_SKIP_DNS_SERVER, NULL, addrs, &buf_len);
    if (ret == ERROR_BUFFER_OVERFLOW) {
        free(addrs);
        addrs = (IP_ADAPTER_ADDRESSES *)malloc(buf_len);
        if (!addrs) return;
        ret = GetAdaptersAddresses(AF_UNSPEC, GAA_FLAG_SKIP_ANYCAST | GAA_FLAG_SKIP_MULTICAST | GAA_FLAG_SKIP_DNS_SERVER, NULL, addrs, &buf_len);
    }
    if (ret != NO_ERROR) {
        free(addrs);
        return;
    }

    size_t cap = 16;
    m->items = (adapter_label_t *)calloc(cap, sizeof(adapter_label_t));
    if (!m->items) {
        free(addrs);
        return;
    }
    for (IP_ADAPTER_ADDRESSES *cur = addrs; cur; cur = cur->Next) {
        if (!cur->AdapterName || !cur->FriendlyName) continue;
        if (m->count == cap) {
            cap *= 2;
            adapter_label_t *grown = (adapter_label_t *)realloc(m->items, cap * sizeof(adapter_label_t));
            if (!grown) break;
            m->items = grown;
        }
        m->items[m->count].guid = _strdup(cur->AdapterName);
        m->items[m->count].friendly = wide_to_utf8(cur->FriendlyName);
        m->count++;
    }
    free(addrs);
}

static const char *adapter_map_find(const adapter_map_t *m, const char *npf_name) {
    if (!npf_name) return NULL;
    const char *brace = strchr(npf_name, '{');
    if (!brace) return NULL;
    for (size_t i = 0; i < m->count; i++) {
        if (m->items[i].guid && _stricmp(m->items[i].guid, brace) == 0) {
            return m->items[i].friendly;
        }
    }
    return NULL;
}

/* -------------------- pcapng writer (SHB + IDB + EPB) -------------------- */

static uint16_t rd_u16be(const uint8_t *p) {
    return (uint16_t)(((uint16_t)p[0] << 8) | p[1]);
}

static uint32_t rd_u32le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void put_u16le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xffU);
    p[1] = (uint8_t)((v >> 8) & 0xffU);
}

static void put_u32le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xffU);
    p[1] = (uint8_t)((v >> 8) & 0xffU);
    p[2] = (uint8_t)((v >> 16) & 0xffU);
    p[3] = (uint8_t)((v >> 24) & 0xffU);
}

static bool write_pcapng_header_ex(FILE *fp, uint16_t linktype0, bool has_idb1, uint16_t linktype1, uint32_t snaplen) {
    uint8_t hdr[28 + 20 + 20];
    memset(hdr, 0, sizeof(hdr));
    /* SHB (28 bytes) */
    put_u32le(hdr + 0,  0x0a0d0d0aU);
    put_u32le(hdr + 4,  28U);
    put_u32le(hdr + 8,  0x1a2b3c4dU);
    put_u16le(hdr + 12, 1U);
    put_u16le(hdr + 14, 0U);
    put_u32le(hdr + 16, 0xffffffffU);
    put_u32le(hdr + 20, 0xffffffffU);
    put_u32le(hdr + 24, 28U);

    /* IDB #0 (20 bytes, default if_tsresol = 10^-6 s = microseconds) */
    put_u32le(hdr + 28, 0x00000001U);
    put_u32le(hdr + 32, 20U);
    put_u16le(hdr + 36, linktype0);
    put_u16le(hdr + 38, 0U);
    put_u32le(hdr + 40, snaplen);
    put_u32le(hdr + 44, 20U);

    size_t write_len = 48U;
    if (has_idb1) {
        /* IDB #1 (20 bytes, loopback sidecar DLT_RAW=101) */
        put_u32le(hdr + 48, 0x00000001U);
        put_u32le(hdr + 52, 20U);
        put_u16le(hdr + 56, linktype1);
        put_u16le(hdr + 58, 0U);
        put_u32le(hdr + 60, snaplen);
        put_u32le(hdr + 64, 20U);
        write_len = 68U;
    }

    if (fwrite(hdr, 1, write_len, fp) != write_len) return false;
    return fflush(fp) == 0;
}

static bool write_pcapng_epb_if(
    FILE *fp,
    uint32_t iface_id,
    uint64_t ts_us,
    uint32_t caplen,
    uint32_t origlen,
    const uint8_t *data,
    uint8_t **scratch,
    size_t *scratch_cap
) {
    if (caplen > 16U * 1024U * 1024U) return false;
    uint32_t pad = (4U - (caplen % 4U)) % 4U;
    uint32_t total = 32U + caplen + pad;

    if ((size_t)total > *scratch_cap) {
        size_t next_cap = (size_t)total + 4096U;
        uint8_t *nb = (uint8_t *)realloc(*scratch, next_cap);
        if (!nb) return false;
        *scratch = nb;
        *scratch_cap = next_cap;
    }

    uint8_t *b = *scratch;
    put_u32le(b + 0,  0x00000006U);
    put_u32le(b + 4,  total);
    put_u32le(b + 8,  iface_id);
    put_u32le(b + 12, (uint32_t)(ts_us >> 32));
    put_u32le(b + 16, (uint32_t)(ts_us & 0xffffffffULL));
    put_u32le(b + 20, caplen);
    put_u32le(b + 24, origlen);
    if (caplen > 0) memcpy(b + 28, data, caplen);
    if (pad > 0) memset(b + 28 + caplen, 0, pad);
    put_u32le(b + 28 + caplen + pad, total);

    if (fwrite(b, 1, total, fp) != total) return false;
    return fflush(fp) == 0;
}

typedef struct {
    CRITICAL_SECTION lock;
    bool lock_init;
    FILE *fp;
    uint8_t *scratch;
    size_t scratch_cap;
    uint64_t written;
    uint64_t loopback_written;
    uint64_t bytes_written;
    uint64_t max_packets;
    bool write_failed;
} ak_pcap_writer_t;

static void pcap_writer_init(ak_pcap_writer_t *w, FILE *fp, uint64_t initial_bytes, uint64_t max_packets) {
    memset(w, 0, sizeof(*w));
    InitializeCriticalSection(&w->lock);
    w->lock_init = true;
    w->fp = fp;
    w->bytes_written = initial_bytes;
    w->max_packets = max_packets;
}

static bool pcap_writer_write(
    ak_pcap_writer_t *w,
    uint32_t iface_id,
    uint64_t ts_us,
    uint32_t caplen,
    uint32_t origlen,
    const uint8_t *data,
    bool is_loopback
) {
    if (!w || !w->lock_init) return false;
    EnterCriticalSection(&w->lock);
    if (!w->fp || w->write_failed) {
        LeaveCriticalSection(&w->lock);
        return false;
    }
    if (!write_pcapng_epb_if(w->fp, iface_id, ts_us, caplen, origlen, data, &w->scratch, &w->scratch_cap)) {
        w->write_failed = true;
        InterlockedExchange(&g_stop_requested, 1);
        LeaveCriticalSection(&w->lock);
        return false;
    }
    w->written++;
    if (is_loopback) w->loopback_written++;
    w->bytes_written += 32ULL + (uint64_t)caplen + (uint64_t)((4U - (caplen % 4U)) % 4U);
    if (w->max_packets > 0 && w->written >= w->max_packets) {
        InterlockedExchange(&g_stop_requested, 1);
    }
    LeaveCriticalSection(&w->lock);
    return true;
}

static void pcap_writer_close(ak_pcap_writer_t *w, bool free_resources) {
    if (!w || !w->lock_init) return;
    EnterCriticalSection(&w->lock);
    if (w->fp) {
        fflush(w->fp);
        fclose(w->fp);
        w->fp = NULL;
    }
    if (free_resources) {
        free(w->scratch);
        w->scratch = NULL;
        w->scratch_cap = 0;
    }
    LeaveCriticalSection(&w->lock);
    if (free_resources) {
        DeleteCriticalSection(&w->lock);
        w->lock_init = false;
    }
}

static uint64_t now_unix_us(void) {
    FILETIME ft;
    GetSystemTimeAsFileTime(&ft);
    uint64_t v = ((uint64_t)ft.dwHighDateTime << 32) | (uint64_t)ft.dwLowDateTime;
    const uint64_t EPOCH_DIFF_100NS = 116444736000000000ULL;
    if (v <= EPOCH_DIFF_100NS) return 0;
    return (v - EPOCH_DIFF_100NS) / 10ULL;
}

static bool is_all_digits(const char *s) {
    if (!s || !s[0]) return false;
    for (const char *p = s; *p; p++) {
        if (*p < '0' || *p > '9') return false;
    }
    return true;
}

/* -------------------- O(1) TCP port bitmap filter for ETW -------------------- */

typedef struct {
    bool enabled;
    uint8_t bits[8192]; /* 65536 bits */
} port_filter_t;

static void port_filter_add_range(port_filter_t *pf, long lo, long hi) {
    if (lo < 1 || hi < 1 || lo > 65535 || hi > 65535 || lo > hi) return;
    for (long p = lo; p <= hi; p++) {
        pf->bits[p >> 3] |= (uint8_t)(1U << (p & 7));
    }
    pf->enabled = true;
}

static inline bool port_filter_match(const port_filter_t *pf, uint16_t sport, uint16_t dport) {
    if (!pf->enabled) return true;
    return ((pf->bits[sport >> 3] & (1U << (sport & 7))) != 0) ||
           ((pf->bits[dport >> 3] & (1U << (dport & 7))) != 0);
}

/* Parses either "6000-6009,6100-6109" or BPF like "tcp portrange 6000-6009 or tcp port 6101". */
static void port_filter_parse(port_filter_t *pf, const char *ports_spec, const char *bpf_filter) {
    memset(pf, 0, sizeof(*pf));
    if (ports_spec && ports_spec[0]) {
        const char *p = ports_spec;
        while (*p) {
            while (*p && (*p == ',' || isspace((unsigned char)*p))) p++;
            if (!*p) break;
            char *end1 = NULL;
            long a = strtol(p, &end1, 10);
            if (end1 == p) {
                while (*p && *p != ',') p++;
                continue;
            }
            p = end1;
            while (*p && isspace((unsigned char)*p)) p++;
            if (*p == '-') {
                p++;
                char *end2 = NULL;
                long b = strtol(p, &end2, 10);
                if (end2 > p) {
                    port_filter_add_range(pf, a, b);
                    p = end2;
                }
            } else {
                port_filter_add_range(pf, a, a);
            }
        }
        if (pf->enabled) return;
    }

    if (bpf_filter && bpf_filter[0]) {
        const char *p = bpf_filter;
        while (*p) {
            bool word_start = (p == bpf_filter) || !isalnum((unsigned char)p[-1]);
            if (word_start && _strnicmp(p, "portrange", 9) == 0 && !isalnum((unsigned char)p[9])) {
                const char *q = p + 9;
                while (*q && isspace((unsigned char)*q)) q++;
                char *end1 = NULL;
                long a = strtol(q, &end1, 10);
                if (end1 > q && *end1 == '-') {
                    char *end2 = NULL;
                    long b = strtol(end1 + 1, &end2, 10);
                    if (end2 > end1 + 1) {
                        port_filter_add_range(pf, a, b);
                        p = end2;
                        continue;
                    }
                }
                p = q;
                if (!*p) break;
                continue;
            } else if (word_start && _strnicmp(p, "port", 4) == 0 && !isalnum((unsigned char)p[4])) {
                const char *q = p + 4;
                while (*q && isspace((unsigned char)*q)) q++;
                char *end1 = NULL;
                long a = strtol(q, &end1, 10);
                if (end1 > q) {
                    port_filter_add_range(pf, a, a);
                    p = end1;
                    continue;
                }
                p = q;
                if (!*p) break;
                continue;
            }
            p++;
        }
    }
}

/* -------------------- Process-Scoped Local Proxy Loopback Sidecar -------------------- */

#define AK_MAX_PROXY_PIDS  16
#define AK_MAX_PROXY_FLOWS 256

typedef enum {
    PROXY_FLOW_UNKNOWN = 0,
    PROXY_FLOW_GAME    = 1,
    PROXY_FLOW_NOISE   = 2
} ak_proxy_verdict_t;

typedef struct {
    bool active;
    uint8_t client_ip[4];
    uint8_t proxy_ip[4];
    uint16_t client_port;
    uint16_t proxy_port;
    ak_proxy_verdict_t verdict;
    ULONGLONG last_seen_tick;
    bool in_table;
} ak_proxy_flow_t;

typedef struct {
    wchar_t proc_name_w[64];
    DWORD pinned_pid;
    DWORD pids[AK_MAX_PROXY_PIDS];
    size_t pid_count;
    ULONGLONG last_pid_scan_tick;
    ULONGLONG last_tcp_scan_tick;
    ULONGLONG burst_window_tick;
    uint32_t burst_scans;
    uint8_t *tcp_buf;
    DWORD tcp_buf_cap;
    uint8_t listen_bits[8192];
    ak_proxy_flow_t flows[AK_MAX_PROXY_FLOWS];
    volatile LONG detected_proxy_port;
    volatile LONG detected_game_pid;
    volatile LONG dropped_noise_flows;
} ak_proxy_tracker_t;

static void copy_wide_trunc(wchar_t *dst, size_t cap, const wchar_t *src) {
    if (!dst || cap == 0) return;
    size_t i = 0;
    if (src) {
        while (i + 1 < cap && src[i] != L'\0') {
            dst[i] = src[i];
            i++;
        }
    }
    dst[i] = L'\0';
}

static void proxy_tracker_init(ak_proxy_tracker_t *t, const char *proc_name_u8, DWORD pinned_pid) {
    memset(t, 0, sizeof(*t));
    t->pinned_pid = pinned_pid;
    if (proc_name_u8 && proc_name_u8[0]) {
        wchar_t *w = utf8_to_wide(proc_name_u8);
        if (w) {
            copy_wide_trunc(t->proc_name_w, sizeof(t->proc_name_w) / sizeof(t->proc_name_w[0]), w);
            free(w);
        }
    }
    if (!t->proc_name_w[0]) {
        copy_wide_trunc(t->proc_name_w, sizeof(t->proc_name_w) / sizeof(t->proc_name_w[0]), L"Arknights.exe");
    }
}

static void proxy_tracker_cleanup(ak_proxy_tracker_t *t) {
    if (!t) return;
    free(t->tcp_buf);
    t->tcp_buf = NULL;
    t->tcp_buf_cap = 0;
}

static bool proxy_tracker_has_pid(const ak_proxy_tracker_t *t, DWORD pid) {
    if (pid == 0) return false;
    for (size_t i = 0; i < t->pid_count; i++) {
        if (t->pids[i] == pid) return true;
    }
    return false;
}

static void proxy_tracker_refresh_pids(ak_proxy_tracker_t *t, ULONGLONG now_tick) {
    t->last_pid_scan_tick = now_tick;
    t->pid_count = 0;
    if (t->pinned_pid != 0) {
        t->pids[0] = t->pinned_pid;
        t->pid_count = 1;
        InterlockedExchange(&t->detected_game_pid, (LONG)t->pinned_pid);
        return;
    }

    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (snap == INVALID_HANDLE_VALUE) return;
    PROCESSENTRY32W pe;
    memset(&pe, 0, sizeof(pe));
    pe.dwSize = (DWORD)sizeof(pe);
    if (Process32FirstW(snap, &pe)) {
        do {
            if (_wcsicmp(pe.szExeFile, t->proc_name_w) == 0) {
                if (t->pid_count < AK_MAX_PROXY_PIDS) {
                    t->pids[t->pid_count++] = pe.th32ProcessID;
                }
            }
        } while (Process32NextW(snap, &pe));
    }
    CloseHandle(snap);
    if (t->pid_count > 0) {
        InterlockedExchange(&t->detected_game_pid, (LONG)t->pids[0]);
    }
}

static ak_proxy_flow_t *proxy_tracker_upsert_flow(
    ak_proxy_tracker_t *t,
    const uint8_t client_ip[4],
    uint16_t client_port,
    const uint8_t proxy_ip[4],
    uint16_t proxy_port,
    ULONGLONG now_tick
) {
    ak_proxy_flow_t *free_slot = NULL;
    ak_proxy_flow_t *oldest_slot = &t->flows[0];
    for (int i = 0; i < AK_MAX_PROXY_FLOWS; i++) {
        ak_proxy_flow_t *f = &t->flows[i];
        if (!f->active) {
            if (!free_slot) free_slot = f;
            continue;
        }
        bool same_fwd = (f->client_port == client_port && f->proxy_port == proxy_port &&
                         memcmp(f->client_ip, client_ip, 4) == 0 && memcmp(f->proxy_ip, proxy_ip, 4) == 0);
        bool same_rev = (f->client_port == proxy_port && f->proxy_port == client_port &&
                         memcmp(f->client_ip, proxy_ip, 4) == 0 && memcmp(f->proxy_ip, client_ip, 4) == 0);
        if (same_fwd || same_rev) {
            f->last_seen_tick = now_tick;
            f->in_table = true;
            return f;
        }
        if (f->last_seen_tick < oldest_slot->last_seen_tick) {
            oldest_slot = f;
        }
    }
    ak_proxy_flow_t *dst = free_slot ? free_slot : oldest_slot;
    memset(dst, 0, sizeof(*dst));
    dst->active = true;
    memcpy(dst->client_ip, client_ip, 4);
    memcpy(dst->proxy_ip, proxy_ip, 4);
    dst->client_port = client_port;
    dst->proxy_port = proxy_port;
    dst->verdict = PROXY_FLOW_UNKNOWN;
    dst->last_seen_tick = now_tick;
    dst->in_table = true;
    return dst;
}

static void proxy_tracker_refresh_tcp(ak_proxy_tracker_t *t, ULONGLONG now_tick) {
    t->last_tcp_scan_tick = now_tick;
    if (t->pid_count == 0) return;

    DWORD needed = t->tcp_buf_cap ? t->tcp_buf_cap : 32768U;
    DWORD rc = ERROR_INSUFFICIENT_BUFFER;
    for (int attempt = 0; attempt < 3; attempt++) {
        if (!t->tcp_buf || needed > t->tcp_buf_cap) {
            uint8_t *nb = (uint8_t *)realloc(t->tcp_buf, (size_t)needed);
            if (!nb) return;
            t->tcp_buf = nb;
            t->tcp_buf_cap = needed;
        }
        DWORD size_arg = t->tcp_buf_cap;
        rc = GetExtendedTcpTable(t->tcp_buf, &size_arg, FALSE, AF_INET, TCP_TABLE_OWNER_PID_ALL, 0);
        if (rc == NO_ERROR) break;
        if (rc != ERROR_INSUFFICIENT_BUFFER) return;
        needed = size_arg + 8192U;
    }
    if (rc != NO_ERROR || !t->tcp_buf) return;

    const MIB_TCPTABLE_OWNER_PID *tbl = (const MIB_TCPTABLE_OWNER_PID *)t->tcp_buf;
    memset(t->listen_bits, 0, sizeof(t->listen_bits));
    for (DWORD i = 0; i < tbl->dwNumEntries; i++) {
        const MIB_TCPROW_OWNER_PID *row = &tbl->table[i];
        if (row->dwState != MIB_TCP_STATE_LISTEN) continue;
        uint8_t lip[4];
        memcpy(lip, &row->dwLocalAddr, 4);
        if (lip[0] == 127U || (lip[0] == 0U && lip[1] == 0U && lip[2] == 0U && lip[3] == 0U)) {
            uint16_t lp = ntohs((uint16_t)(row->dwLocalPort & 0xFFFFU));
            t->listen_bits[lp >> 3] |= (uint8_t)(1U << (lp & 7));
        }
    }

    for (int i = 0; i < AK_MAX_PROXY_FLOWS; i++) {
        t->flows[i].in_table = false;
    }

    uint16_t seen_game_proxy_port = 0;
    uint16_t seen_unknown_proxy_port = 0;
    for (DWORD i = 0; i < tbl->dwNumEntries; i++) {
        const MIB_TCPROW_OWNER_PID *row = &tbl->table[i];
        if (row->dwState == MIB_TCP_STATE_LISTEN) continue;
        if (!proxy_tracker_has_pid(t, row->dwOwningPid)) continue;
        uint8_t lip[4], rip[4];
        memcpy(lip, &row->dwLocalAddr, 4);
        memcpy(rip, &row->dwRemoteAddr, 4);
        if (lip[0] != 127U || rip[0] != 127U) continue;
        uint16_t lp = ntohs((uint16_t)(row->dwLocalPort & 0xFFFFU));
        uint16_t rp = ntohs((uint16_t)(row->dwRemotePort & 0xFFFFU));
        if (lp == 0 || rp == 0) continue;

    /* 生产模式下（按进程名匹配，非 --proxy-pid 同进程自测）跳过游戏进程内部自回环 IPC（两端均属游戏自身 PID） */
        if (t->pinned_pid == 0) {
            bool is_self_ipc = false;
            for (DWORD j = 0; j < tbl->dwNumEntries; j++) {
                const MIB_TCPROW_OWNER_PID *peer = &tbl->table[j];
                if (peer->dwState == MIB_TCP_STATE_LISTEN) continue;
                if (peer->dwLocalAddr == row->dwRemoteAddr &&
                    peer->dwLocalPort == row->dwRemotePort &&
                    peer->dwRemoteAddr == row->dwLocalAddr &&
                    peer->dwRemotePort == row->dwLocalPort) {
                    if (proxy_tracker_has_pid(t, peer->dwOwningPid)) {
                        is_self_ipc = true;
                    }
                    break;
                }
            }
            if (is_self_ipc) continue;
        }

        /* 若本地与远端共享同一 PID（如自测节点同时做服务端与客户端），跳过服务端 accept 侧条目 */
        bool lp_listening = (t->listen_bits[lp >> 3] & (1U << (lp & 7))) != 0;
        bool rp_listening = (t->listen_bits[rp >> 3] & (1U << (rp & 7))) != 0;
        if (lp_listening && !rp_listening) continue;

        ak_proxy_flow_t *f = proxy_tracker_upsert_flow(t, lip, lp, rip, rp, now_tick);
        if (f) {
            if (f->verdict == PROXY_FLOW_GAME) {
                seen_game_proxy_port = f->proxy_port;
            } else if (f->verdict == PROXY_FLOW_UNKNOWN && seen_unknown_proxy_port == 0) {
                seen_unknown_proxy_port = f->proxy_port;
            }
        }
    }

    /* 保留已消失连接的 30s 宽限期，避免丢弃尾随 FIN/RST */
    for (int i = 0; i < AK_MAX_PROXY_FLOWS; i++) {
        ak_proxy_flow_t *f = &t->flows[i];
        if (f->active && !f->in_table && now_tick > f->last_seen_tick && (now_tick - f->last_seen_tick) > 30000ULL) {
            f->active = false;
        }
    }

    uint16_t seen_proxy_port = seen_game_proxy_port ? seen_game_proxy_port : seen_unknown_proxy_port;
    if (seen_proxy_port != 0) {
        InterlockedExchange(&t->detected_proxy_port, (LONG)seen_proxy_port);
    }
}

static ak_proxy_flow_t *proxy_tracker_find_flow(
    ak_proxy_tracker_t *t,
    const uint8_t src_ip[4],
    uint16_t sport,
    const uint8_t dst_ip[4],
    uint16_t dport,
    bool *out_is_c2s
) {
    for (int i = 0; i < AK_MAX_PROXY_FLOWS; i++) {
        ak_proxy_flow_t *f = &t->flows[i];
        if (!f->active) continue;
        if (f->client_port == sport && f->proxy_port == dport &&
            memcmp(f->client_ip, src_ip, 4) == 0 && memcmp(f->proxy_ip, dst_ip, 4) == 0) {
            if (out_is_c2s) *out_is_c2s = true;
            return f;
        }
        if (f->client_port == dport && f->proxy_port == sport &&
            memcmp(f->client_ip, dst_ip, 4) == 0 && memcmp(f->proxy_ip, src_ip, 4) == 0) {
            if (out_is_c2s) *out_is_c2s = false;
            return f;
        }
    }
    return NULL;
}

static bool is_loopback_obvious_noise_payload(const uint8_t *pay, uint32_t pay_len) {
    if (pay_len >= 3U && pay[0] == 0x16U && pay[1] == 0x03U && pay[2] <= 0x04U) {
        return true; /* TLS ClientHello */
    }
    if (pay_len >= 4U) {
        if (memcmp(pay, "GET ", 4) == 0 ||
            memcmp(pay, "POST", 4) == 0 ||
            memcmp(pay, "PUT ", 4) == 0 ||
            memcmp(pay, "HEAD", 4) == 0 ||
            memcmp(pay, "DELE", 4) == 0 ||
            memcmp(pay, "OPTI", 4) == 0 ||
            memcmp(pay, "PATC", 4) == 0 ||
            memcmp(pay, "PRI ", 4) == 0) {
            return true; /* Plain non-CONNECT HTTP */
        }
    }
    if (pay_len >= 12U && memcmp(pay, "CONNECT ", 8) == 0) {
        /* 跳过明确指向 :443 / :80 的 HTTPS/HTTP 隧道（如 Clash 转发的 CDN/埋点流量），保留非 Web 端口（如 6000-6109） */
        uint32_t max_scan = pay_len < 256U ? pay_len : 256U;
        uint32_t sp = 8U;
        while (sp < max_scan && pay[sp] != ' ' && pay[sp] != '\r' && pay[sp] != '\n') sp++;
        if (sp > 11U && pay[sp] == ' ') {
            if ((sp >= 12U && memcmp(pay + sp - 4U, ":443", 4) == 0) ||
                (sp >= 11U && memcmp(pay + sp - 3U, ":80", 3) == 0)) {
                return true;
            }
        }
    }
    return false;
}

typedef struct {
    ak_pcap_writer_t *writer;
    const wpcap_api_t *pcap_api;
    const cap_runtime_t *rt;
    uint32_t iface_id;
    const char *req_mode;     /* "auto" | "raw" | "npcap" | "off" */
    char resolved_kind[16];   /* "npcap" | "raw" | "off" */
    char init_note[192];
    HANDLE thread;
    HANDLE init_event;
    volatile LONG stop_flag;
    CRITICAL_SECTION handle_lock;
    bool handle_lock_ready;
    pcap_t *npcap_handle;
    ak_proxy_tracker_t tracker;
    uint64_t total_loopback_tcp;
} ak_loopback_sidecar_t;

static void loopback_handle_ipv4_tcp(
    ak_loopback_sidecar_t *sc,
    uint64_t ts_us,
    const uint8_t *ip,
    uint32_t ip_len,
    ULONGLONG now_tick
) {
    if (ip_len < 40U) return;
    if ((ip[0] >> 4) != 4U) return;
    if (ip[9] != 6U) return; /* TCP only */
    if ((rd_u16be(ip + 6) & 0x1fffU) != 0U) return;
    if (ip[12] != 127U || ip[16] != 127U) return;

    uint32_t ihl = (uint32_t)(ip[0] & 0x0fU) * 4U;
    if (ihl < 20U || ihl > ip_len || ip_len - ihl < 20U) return;
    uint32_t ip_total = (uint32_t)rd_u16be(ip + 2);
    if (ip_total == 0U || ip_total > ip_len) ip_total = ip_len;
    if (ip_total < ihl + 20U) return;

    const uint8_t *tcp = ip + ihl;
    uint32_t tcp_len = ip_total - ihl;
    uint32_t doff = (uint32_t)(tcp[12] >> 4) * 4U;
    if (doff < 20U || doff > tcp_len) return;

    uint16_t sport = rd_u16be(tcp + 0);
    uint16_t dport = rd_u16be(tcp + 2);
    uint8_t flags = tcp[13];
    const uint8_t *payload = tcp + doff;
    uint32_t pay_len = tcp_len - doff;

    sc->total_loopback_tcp++;

    bool is_c2s = false;
    ak_proxy_flow_t *flow = proxy_tracker_find_flow(&sc->tracker, ip + 12, sport, ip + 16, dport, &is_c2s);
    if (!flow) {
        bool is_syn = (flags & 0x02U) != 0U;
        LONG known_proxy = InterlockedCompareExchange(&sc->tracker.detected_proxy_port, 0, 0);
        bool touches_known_proxy = (known_proxy > 0) &&
                                   ((uint32_t)sport == (uint32_t)known_proxy || (uint32_t)dport == (uint32_t)known_proxy);
        if (sc->tracker.last_pid_scan_tick == 0ULL || (now_tick - sc->tracker.last_pid_scan_tick) >= 1000ULL) {
            proxy_tracker_refresh_pids(&sc->tracker, now_tick);
        }
        if (sc->tracker.pid_count > 0) {
            bool need_refresh = false;
            if ((now_tick - sc->tracker.last_tcp_scan_tick) >= 250ULL) {
                need_refresh = true;
            } else if (is_syn || (touches_known_proxy && pay_len > 0U)) {
                if (now_tick - sc->tracker.burst_window_tick >= 100ULL) {
                    sc->tracker.burst_window_tick = now_tick;
                    sc->tracker.burst_scans = 0U;
                }
                if (sc->tracker.burst_scans < 32U) {
                    sc->tracker.burst_scans++;
                    need_refresh = true;
                }
            }
            if (need_refresh) {
                proxy_tracker_refresh_tcp(&sc->tracker, now_tick);
                flow = proxy_tracker_find_flow(&sc->tracker, ip + 12, sport, ip + 16, dport, &is_c2s);
            }
        }
    }
    if (!flow) return;

    flow->last_seen_tick = now_tick;
    if (flow->verdict == PROXY_FLOW_NOISE) {
        /* 跳过已判定的非游戏 HTTPS/HTTP 流，减少落盘并避免记录无关明文请求 */
        if ((flags & 0x05U) != 0U) {
            flow->active = false;
        }
        return;
    }

    if (flow->verdict == PROXY_FLOW_UNKNOWN && is_c2s && pay_len >= 4U) {
        if (is_loopback_obvious_noise_payload(payload, pay_len)) {
            flow->verdict = PROXY_FLOW_NOISE;
            InterlockedIncrement(&sc->tracker.dropped_noise_flows);
            return;
        }
        flow->verdict = PROXY_FLOW_GAME;
    }

    /* 跳过纯 ACK 空包（不携带负载且无 SYN/FIN/RST），大幅降低回环文件体积 */
    if (pay_len == 0U && (flags & 0x07U) == 0U) return;

    uint32_t caplen = ip_total;
    if (caplen > AK_SNAPLEN) caplen = AK_SNAPLEN;
    pcap_writer_write(sc->writer, sc->iface_id, ts_us, caplen, ip_total, ip, true);
}

static void loopback_periodic_maintenance(ak_loopback_sidecar_t *sc, ULONGLONG now_tick) {
    if (sc->tracker.last_pid_scan_tick == 0ULL || (now_tick - sc->tracker.last_pid_scan_tick) >= 1000ULL) {
        proxy_tracker_refresh_pids(&sc->tracker, now_tick);
    }
    if (sc->tracker.pid_count > 0 &&
        (sc->tracker.last_tcp_scan_tick == 0ULL || (now_tick - sc->tracker.last_tcp_scan_tick) >= 250ULL)) {
        proxy_tracker_refresh_tcp(&sc->tracker, now_tick);
    }
}

static char *find_npcap_loopback_device(const wpcap_api_t *api) {
    if (!api || !api->findalldevs || !api->freealldevs) return NULL;
    char errbuf[PCAP_ERRBUF_SIZE] = {0};
    ak_pcap_if_t *alldevs = NULL;
    if (api->findalldevs(&alldevs, errbuf) != 0 || !alldevs) return NULL;
    char *found = NULL;
    for (ak_pcap_if_t *d = alldevs; d; d = d->next) {
        if (d->name && (_stricmp(d->name, "\\Device\\NPF_Loopback") == 0 || strstr(d->name, "NPF_Loopback") != NULL)) {
            found = _strdup(d->name);
            break;
        }
    }
    api->freealldevs(alldevs);
    return found;
}

static bool loopback_run_npcap(ak_loopback_sidecar_t *sc, const char *dev_name) {
    char pcap_err[PCAP_ERRBUF_SIZE] = {0};
    pcap_t *h = sc->pcap_api->open_live(dev_name, AK_SNAPLEN, 0, 25, pcap_err);
    if (!h) {
        snprintf(sc->init_note, sizeof(sc->init_note), "NPF_Loopback open failed: %s", pcap_err);
        return false;
    }
    if (sc->pcap_api->setmintocopy) {
        sc->pcap_api->setmintocopy(h, 1);
    }
    ak_bpf_program_t prog = {0};
    if (sc->pcap_api->compile(h, &prog, "ip and tcp", 1, PCAP_NETMASK_UNKNOWN) == 0) {
        if (sc->pcap_api->setfilter(h, &prog) != 0) {
            rt_write_log(sc->rt, "warn: loopback BPF setfilter failed (%s); continuing unfiltered", sc->pcap_api->geterr(h));
        }
        sc->pcap_api->freecode(&prog);
    }
    int dlt = sc->pcap_api->datalink(h);
    EnterCriticalSection(&sc->handle_lock);
    sc->npcap_handle = h;
    LeaveCriticalSection(&sc->handle_lock);
    snprintf(sc->resolved_kind, sizeof(sc->resolved_kind), "npcap");
    snprintf(sc->init_note, sizeof(sc->init_note), "NPF_Loopback (dlt=%d)", dlt);
    if (sc->init_event) SetEvent(sc->init_event);

    while (!InterlockedCompareExchange(&sc->stop_flag, 0, 0) &&
           !InterlockedCompareExchange(&g_stop_requested, 0, 0)) {
        ULONGLONG now_tick = GetTickCount64();
        loopback_periodic_maintenance(sc, now_tick);

        ak_pcap_pkthdr_t *pkthdr = NULL;
        const uint8_t *pktdata = NULL;
        int rc = sc->pcap_api->next_ex(h, &pkthdr, &pktdata);
        if (rc == 1 && pkthdr && pktdata) {
            uint64_t ts_us = (uint64_t)(uint32_t)pkthdr->ts.tv_sec * 1000000ULL
                           + (uint64_t)(uint32_t)pkthdr->ts.tv_usec;
            const uint8_t *ip = NULL;
            uint32_t ip_len = 0;
            if (dlt == 0) {
                /* DLT_NULL: 4B AF_INET=2 (little-endian) + IPv4 */
                if (pkthdr->caplen >= 24U && rd_u32le(pktdata) == 2U) {
                    ip = pktdata + 4;
                    ip_len = pkthdr->caplen - 4U;
                }
            } else if (dlt == 101 || dlt == 12 || dlt == 228) {
                ip = pktdata;
                ip_len = pkthdr->caplen;
            }
            if (ip && ip_len >= 40U) {
                loopback_handle_ipv4_tcp(sc, ts_us, ip, ip_len, GetTickCount64());
            }
        } else if (rc == 0) {
            continue;
        } else {
            break;
        }
    }

    EnterCriticalSection(&sc->handle_lock);
    sc->npcap_handle = NULL;
    LeaveCriticalSection(&sc->handle_lock);
    sc->pcap_api->close(h);
    return true;
}

static bool loopback_run_raw(ak_loopback_sidecar_t *sc) {
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        snprintf(sc->init_note, sizeof(sc->init_note), "WSAStartup failed");
        return false;
    }
    SOCKET s = socket(AF_INET, SOCK_RAW, IPPROTO_IP);
    if (s == INVALID_SOCKET) {
        snprintf(sc->init_note, sizeof(sc->init_note), "socket(SOCK_RAW) failed (wsa=%d)", WSAGetLastError());
        WSACleanup();
        return false;
    }
    int rcvbuf = 4 * 1024 * 1024;
    (void)setsockopt(s, SOL_SOCKET, SO_RCVBUF, (const char *)&rcvbuf, (int)sizeof(rcvbuf));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = 0;
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (bind(s, (struct sockaddr *)&addr, (int)sizeof(addr)) == SOCKET_ERROR) {
        snprintf(sc->init_note, sizeof(sc->init_note), "bind(127.0.0.1) failed (wsa=%d)", WSAGetLastError());
        closesocket(s);
        WSACleanup();
        return false;
    }

    DWORD opt = RCVALL_ON;
    DWORD out_bytes = 0;
    if (WSAIoctl(s, SIO_RCVALL, &opt, (DWORD)sizeof(opt), NULL, 0, &out_bytes, NULL, NULL) == SOCKET_ERROR) {
        snprintf(sc->init_note, sizeof(sc->init_note), "WSAIoctl(SIO_RCVALL) failed (wsa=%d)", WSAGetLastError());
        closesocket(s);
        WSACleanup();
        return false;
    }

    snprintf(sc->resolved_kind, sizeof(sc->resolved_kind), "raw");
    snprintf(sc->init_note, sizeof(sc->init_note), "Winsock2 SIO_RCVALL 127.0.0.1");
    if (sc->init_event) SetEvent(sc->init_event);

    uint8_t *buf = (uint8_t *)malloc(65536U);
    if (!buf) {
        closesocket(s);
        WSACleanup();
        return true;
    }

    while (!InterlockedCompareExchange(&sc->stop_flag, 0, 0) &&
           !InterlockedCompareExchange(&g_stop_requested, 0, 0)) {
        ULONGLONG now_tick = GetTickCount64();
        loopback_periodic_maintenance(sc, now_tick);

        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(s, &rfds);
        struct timeval tv;
        tv.tv_sec = 0;
        tv.tv_usec = 25000;
        int sr = select(0, &rfds, NULL, NULL, &tv);
        if (sr <= 0) continue;
        int n = recv(s, (char *)buf, 65536, 0);
        if (n <= 0) continue;
        loopback_handle_ipv4_tcp(sc, now_unix_us(), buf, (uint32_t)n, GetTickCount64());
    }

    free(buf);
    closesocket(s);
    WSACleanup();
    return true;
}

static DWORD WINAPI loopback_sidecar_thread(LPVOID param) {
    ak_loopback_sidecar_t *sc = (ak_loopback_sidecar_t *)param;
    const char *mode = (sc->req_mode && sc->req_mode[0]) ? sc->req_mode : "auto";
    bool started = false;

    if (_stricmp(mode, "off") == 0) {
        snprintf(sc->resolved_kind, sizeof(sc->resolved_kind), "off");
        snprintf(sc->init_note, sizeof(sc->init_note), "disabled");
        if (sc->init_event) SetEvent(sc->init_event);
        return 0;
    }

    if (_stricmp(mode, "auto") == 0 || _stricmp(mode, "npcap") == 0) {
        if (sc->pcap_api && sc->pcap_api->dll) {
            char *lb_dev = find_npcap_loopback_device(sc->pcap_api);
            if (lb_dev) {
                started = loopback_run_npcap(sc, lb_dev);
                free(lb_dev);
            } else if (_stricmp(mode, "npcap") == 0) {
                snprintf(sc->init_note, sizeof(sc->init_note), "NPF_Loopback adapter not installed");
            }
        } else if (_stricmp(mode, "npcap") == 0) {
            snprintf(sc->init_note, sizeof(sc->init_note), "wpcap.dll not loaded");
        }
    }

    if (!started && (_stricmp(mode, "auto") == 0 || _stricmp(mode, "raw") == 0)) {
        started = loopback_run_raw(sc);
    }

    if (!started) {
        snprintf(sc->resolved_kind, sizeof(sc->resolved_kind), "off");
        if (sc->init_event) SetEvent(sc->init_event);
        /* 即使回环抓包本身未能启动，仍以极低频只读扫描 TCP 表以便发现游戏走本地代理并向界面告警 */
        while (!InterlockedCompareExchange(&sc->stop_flag, 0, 0) &&
               !InterlockedCompareExchange(&g_stop_requested, 0, 0)) {
            loopback_periodic_maintenance(sc, GetTickCount64());
            Sleep(250);
        }
    }
    return 0;
}

static void loopback_sidecar_start(
    ak_loopback_sidecar_t *sc,
    ak_pcap_writer_t *writer,
    const wpcap_api_t *pcap_api,
    const cap_runtime_t *rt,
    uint32_t iface_id,
    const char *loopback_mode,
    const char *proxy_proc,
    DWORD proxy_pid
) {
    memset(sc, 0, sizeof(*sc));
    sc->writer = writer;
    sc->pcap_api = pcap_api;
    sc->rt = rt;
    sc->iface_id = iface_id;
    sc->req_mode = (loopback_mode && loopback_mode[0]) ? loopback_mode : "auto";
    snprintf(sc->resolved_kind, sizeof(sc->resolved_kind), "off");
    proxy_tracker_init(&sc->tracker, proxy_proc, proxy_pid);

    if (_stricmp(sc->req_mode, "off") == 0) {
        snprintf(sc->init_note, sizeof(sc->init_note), "disabled");
        return;
    }

    InitializeCriticalSection(&sc->handle_lock);
    sc->handle_lock_ready = true;
    sc->init_event = CreateEventW(NULL, TRUE, FALSE, NULL);
    sc->thread = CreateThread(NULL, 0, loopback_sidecar_thread, sc, 0, NULL);
    if (!sc->thread) {
        snprintf(sc->init_note, sizeof(sc->init_note), "CreateThread failed");
        if (sc->init_event) {
            CloseHandle(sc->init_event);
            sc->init_event = NULL;
        }
        DeleteCriticalSection(&sc->handle_lock);
        sc->handle_lock_ready = false;
        return;
    }
    if (sc->init_event) {
        WaitForSingleObject(sc->init_event, 600);
    }
}

static void loopback_sidecar_stop(ak_loopback_sidecar_t *sc) {
    if (!sc) return;
    InterlockedExchange(&sc->stop_flag, 1);
    if (sc->handle_lock_ready) {
        EnterCriticalSection(&sc->handle_lock);
        pcap_t *h = sc->npcap_handle;
        if (h && sc->pcap_api && sc->pcap_api->breakloop) {
            sc->pcap_api->breakloop(h);
        }
        LeaveCriticalSection(&sc->handle_lock);
    }
    bool thread_joined = true;
    if (sc->thread) {
        DWORD wait_rc = WaitForSingleObject(sc->thread, 3000);
        thread_joined = (wait_rc == WAIT_OBJECT_0);
        CloseHandle(sc->thread);
        sc->thread = NULL;
    }
    if (sc->init_event) {
        CloseHandle(sc->init_event);
        sc->init_event = NULL;
    }
    if (sc->handle_lock_ready && thread_joined) {
        DeleteCriticalSection(&sc->handle_lock);
        sc->handle_lock_ready = false;
    }
    proxy_tracker_cleanup(&sc->tracker);
}

static bool loopback_sidecar_poll_proxy(ak_loopback_sidecar_t *sc, cap_runtime_t *rt, const char *run_detail) {
    if (!sc || !rt) return false;
    LONG p = InterlockedCompareExchange(&sc->tracker.detected_proxy_port, 0, 0);
    if (p <= 0 || p > 65535) return false;
    char candidate[64];
    snprintf(candidate, sizeof(candidate), "127.0.0.1:%ld", (long)p);
    if (strcmp(rt->local_proxy, candidate) == 0) return false;
    snprintf(rt->local_proxy, sizeof(rt->local_proxy), "%s", candidate);
    LONG gpid = InterlockedCompareExchange(&sc->tracker.detected_game_pid, 0, 0);
    rt_write_log(rt, "local proxy detected: pid=%ld -> %s (loopback=%s)",
                 (long)gpid, rt->local_proxy, rt->loopback_kind ? rt->loopback_kind : "off");
    rt_write_status(rt, "running", run_detail);
    return true;
}

/* -------------------- Windows Native ETW Backend (ndiscap.sys) -------------------- */

#define ETW_REASM_CAP (65536U + 64U)
#define ETW_REASM_SLOTS 16
#define ETW_RECENT 64

typedef struct {
    uint64_t timestamp, hash;
    bool wifi;
} etw_recent_t;

typedef struct {
    uint64_t ethernet, wifi, unsupported_wifi, ipv4, ipv6, tcp, matched, duplicate, written;
} etw_stats_t;

typedef struct {
    bool active;
    uint32_t miniport_if;
    uint32_t lower_if;
    uint64_t dir_kw;
    uint32_t thread_id;
    uint16_t proc_idx;
    uint64_t kw;
    uint64_t seq_stamp;
    uint64_t last_ts_us;
    uint32_t len;
    uint8_t *buf;
} etw_reasm_slot_t;

typedef struct {
    ak_pcap_writer_t *writer;
    port_filter_t ports;
    uint32_t filter_if_index; /* 0 = capture all interfaces */
    uint64_t total_ev1001;
    etw_stats_t stats;
    etw_recent_t recent[ETW_RECENT];
    unsigned recent_next;
    uint64_t reasm_seq;
    volatile LONG consumer_done;
    volatile LONG consumer_status;
    etw_reasm_slot_t slots[ETW_REASM_SLOTS];
    CRITICAL_SECTION lock;
} etw_cap_ctx_t;

static etw_cap_ctx_t g_etw;

static uint64_t filetime_to_unix_us(int64_t ft100ns) {
    const int64_t EPOCH_DIFF_100NS = 116444736000000000LL;
    if (ft100ns <= EPOCH_DIFF_100NS) return 0;
    return (uint64_t)(ft100ns - EPOCH_DIFF_100NS) / 10ULL;
}

/* Start at EtherType for both Ethernet II and 802.11 LLC/SNAP. */
static const uint8_t *extract_ip_payload(const uint8_t *frame, uint32_t len, uint32_t off, uint32_t *out_l3_len) {
    if (off > len || len - off < 2) return NULL;
    uint16_t etype = rd_u16be(frame + off);
    off += 2;
    for (int depth = 0; depth < 4 && (etype == 0x8100U || etype == 0x88a8U) && len - off >= 4U; depth++) {
        etype = rd_u16be(frame + off + 2);
        off += 4;
    }
    if ((etype == 0x0800U && len - off >= 20U && frame[off] >> 4 == 4) ||
        (etype == 0x86ddU && len - off >= 40U && frame[off] >> 4 == 6)) {
        *out_l3_len = len - off;
        return frame + off;
    }
    if (etype == 0x8864U && len - off >= 8U && frame[off] == 0x11 && frame[off + 1] == 0x00) {
        uint16_t ppp = rd_u16be(frame + off + 6);
        if (ppp == 0x0021U && len - off >= 28U) {
            *out_l3_len = len - (off + 8U);
            return frame + off + 8U;
        }
        if (frame[off + 6] == 0x21U && len - off >= 27U) {
            *out_l3_len = len - (off + 7U);
            return frame + off + 7U;
        }
    }
    return NULL;
}

static const uint8_t *extract_wifi_ip(const uint8_t *frame, uint32_t len, uint32_t *out_l3_len) {
    /* Data/QoS Data only. Do not interpret encrypted, fragmented or aggregated MSDUs as SNAP. */
    if (len < 24 || (frame[0] & 0x4fU) != 0x08U ||
        (frame[1] & 0x44U) || (frame[22] & 0x0fU)) return NULL;
    uint32_t off = (frame[1] & 3U) == 3U ? 30U : 24U; /* Address 4 */
    if (frame[0] & 0x80U) {
        if (len < off + 2 || (frame[off] & 0x80U)) return NULL;
        off += 2; /* QoS control */
        if (frame[1] & 0x80U) off += 4; /* HT control */
    }
    if (len < off + 8 || memcmp(frame + off, "\xaa\xaa\x03\x00\x00", 5) ||
        (frame[off+5] != 0 && frame[off+5] != 0xf8)) return NULL;
    return extract_ip_payload(frame, len, off + 6, out_l3_len);
}

static const uint8_t *extract_l3_ip(const uint8_t *frame, uint32_t len, uint64_t kw, uint32_t *out_l3_len) {
    if (len < 14) return NULL;
    /* Ethernet802.3 (bit 0) -> Ethernet + optional 802.1Q/QinQ VLAN + optional PPPoE (0x8864) */
    if ((kw & 0x1ULL) != 0) {
        return extract_ip_payload(frame, len, 12, out_l3_len);
    }

    if ((kw & 0x10000ULL) != 0) {
        return extract_wifi_ip(frame, len, out_l3_len);
    }

    /* Unknown media: try Ethernet first. Tunnel and WirelessWAN carry raw IP. */
    if (!(kw & (0x200ULL | 0x8000ULL))) {
        const uint8_t *eth_l3 = extract_ip_payload(frame, len, 12, out_l3_len);
        if (eth_l3) return eth_l3;
    }

    if ((len >= 20 && (frame[0] >> 4) == 4) || (len >= 40 && (frame[0] >> 4) == 6)) {
        *out_l3_len = len;
        return frame;
    }
    return NULL;
}

/* Pair identical IP packets from opposite sides of nwifi once. Keep same-media retransmissions. */
static bool etw_media_duplicate(etw_cap_ctx_t *ctx, uint64_t ts, bool wifi, const uint8_t *ip, uint32_t len) {
    uint64_t hash = 14695981039346656037ULL;
    for (uint32_t i = 0; i < len; i++) hash = (hash ^ ip[i]) * 1099511628211ULL;
    for (unsigned i = 0; i < ETW_RECENT; i++) {
        etw_recent_t *p = &ctx->recent[i];
        if (!p->timestamp || p->wifi == wifi || p->hash != hash) continue;
        uint64_t dt = ts >= p->timestamp ? ts - p->timestamp : p->timestamp - ts;
        if (dt <= 50000ULL) {
            p->timestamp = 0;
            return true;
        }
    }
    etw_recent_t *p = &ctx->recent[ctx->recent_next++ % ETW_RECENT];
    p->timestamp = ts;
    p->hash = hash;
    p->wifi = wifi;
    return false;
}

static void etw_handle_full_packet(etw_cap_ctx_t *ctx, uint64_t ts_us, uint64_t kw, const uint8_t *frame, uint32_t len) {
    uint32_t l3_len = 0;
    bool wifi = (kw & 0x10001ULL) == 0x10000ULL;
    if (wifi) ctx->stats.wifi++;
    if (kw & 1ULL) ctx->stats.ethernet++;
    const uint8_t *ip = extract_l3_ip(frame, len, kw, &l3_len);
    if (wifi && !ip) ctx->stats.unsupported_wifi++;
    if (!ip || l3_len < 20) return;
    if ((ip[0] >> 4) == 6) { ctx->stats.ipv6++; return; }
    if ((ip[0] >> 4) != 4) return;
    ctx->stats.ipv4++;
    if (ip[9] != 6) return; /* TCP only */
    ctx->stats.tcp++;
    /* Skip non-initial IPv4 fragments (fragment offset != 0) where bytes [ihl..ihl+3] are not TCP ports */
    if ((rd_u16be(ip + 6) & 0x1fffU) != 0) return;
    uint32_t ihl = (uint32_t)(ip[0] & 0x0fU) * 4U;
    if (ihl < 20 || ihl > l3_len || l3_len - ihl < 20U) return;
    uint32_t total = rd_u16be(ip + 2);
    if (total && total < ihl + 20U) return;
    if (total && total < l3_len) l3_len = total; /* exclude padding/FCS */

    const uint8_t *tcp = ip + ihl;
    uint16_t sport = rd_u16be(tcp + 0);
    uint16_t dport = rd_u16be(tcp + 2);
    if (!port_filter_match(&ctx->ports, sport, dport)) return;
    ctx->stats.matched++;
    if ((wifi || (kw & 1ULL)) && etw_media_duplicate(ctx, ts_us, wifi, ip, l3_len)) {
        ctx->stats.duplicate++;
        return;
    }

    uint32_t caplen = l3_len;
    if (caplen > AK_SNAPLEN) caplen = AK_SNAPLEN;
    if (pcap_writer_write(ctx->writer, 0U, ts_us, caplen, l3_len, ip, false)) ctx->stats.written++;
}

static etw_reasm_slot_t *etw_find_slot(
    etw_cap_ctx_t *ctx,
    uint32_t miniport_if,
    uint32_t lower_if,
    uint64_t dir_kw,
    uint32_t thread_id,
    uint16_t proc_idx
) {
    etw_reasm_slot_t *tid_fallback = NULL;
    for (int i = 0; i < ETW_REASM_SLOTS; i++) {
        etw_reasm_slot_t *s = &ctx->slots[i];
        if (!s->active) continue;
        if (s->miniport_if == miniport_if &&
            s->lower_if == lower_if &&
            s->dir_kw == dir_kw &&
            s->thread_id == thread_id) {
            if (s->proc_idx == proc_idx) return s;
            if (thread_id != 0 && thread_id != 0xFFFFFFFFU && !tid_fallback) {
                tid_fallback = s;
            }
        }
    }
    return tid_fallback;
}

static etw_reasm_slot_t *etw_alloc_slot(
    etw_cap_ctx_t *ctx,
    uint32_t miniport_if,
    uint32_t lower_if,
    uint64_t dir_kw,
    uint32_t thread_id,
    uint16_t proc_idx
) {
    etw_reasm_slot_t *same = etw_find_slot(ctx, miniport_if, lower_if, dir_kw, thread_id, proc_idx);
    if (same) return same;
    etw_reasm_slot_t *victim = &ctx->slots[0];
    for (int i = 0; i < ETW_REASM_SLOTS; i++) {
        if (!ctx->slots[i].active) return &ctx->slots[i];
        if (ctx->slots[i].seq_stamp < victim->seq_stamp) victim = &ctx->slots[i];
    }
    return victim;
}

static ULONG WINAPI on_etw_buffer(PEVENT_TRACE_LOGFILEW logfile) {
    (void)logfile;
    return InterlockedCompareExchange(&g_stop_requested, 0, 0) ? FALSE : TRUE;
}

static void WINAPI on_etw_record(PEVENT_RECORD rec) {
    if (!rec || InterlockedCompareExchange(&g_stop_requested, 0, 0)) return;
    if (!IsEqualGUID(&rec->EventHeader.ProviderId, &GUID_NDIS_PKTCAP)) return;
    if (rec->EventHeader.EventDescriptor.Id != 1001) return;
    if (!rec->UserData || rec->UserDataLength < 12) return;

    const uint8_t *ud = (const uint8_t *)rec->UserData;
    uint32_t miniport_if = rd_u32le(ud + 0);
    uint32_t lower_if = rd_u32le(ud + 4);
    uint32_t frag_size = rd_u32le(ud + 8);
    if (frag_size == 0 || frag_size > (uint32_t)rec->UserDataLength - 12U) return;

    EnterCriticalSection(&g_etw.lock);
    if (!g_etw.writer) {
        LeaveCriticalSection(&g_etw.lock);
        return;
    }

    g_etw.total_ev1001++;
    if (g_etw.filter_if_index != 0 && miniport_if != g_etw.filter_if_index) {
        LeaveCriticalSection(&g_etw.lock);
        return;
    }

    uint64_t kw = rec->EventHeader.EventDescriptor.Keyword;
    uint64_t dir_kw = kw & 0x0000000300000000ULL; /* ut:SendPath | ut:ReceivePath */
    uint32_t thread_id = rec->EventHeader.ThreadId;
#ifdef EVENT_HEADER_FLAG_PROCESSOR_INDEX
    uint16_t proc_idx = (rec->EventHeader.Flags & EVENT_HEADER_FLAG_PROCESSOR_INDEX)
        ? (uint16_t)rec->BufferContext.ProcessorIndex
        : (uint16_t)rec->BufferContext.ProcessorNumber;
#else
    uint16_t proc_idx = (uint16_t)rec->BufferContext.ProcessorNumber;
#endif
    uint64_t ts_us = filetime_to_unix_us(rec->EventHeader.TimeStamp.QuadPart);
    const uint8_t *frag = ud + 12;

    const uint64_t KW_START = 0x0000000040000000ULL;
    const uint64_t KW_END   = 0x0000000080000000ULL;
    bool is_start = (kw & KW_START) != 0;
    bool is_end   = (kw & KW_END) != 0;

    if (is_start && is_end) {
        /* Complete single-event packet (fast path: never disturbs in-flight reassembly slots) */
        etw_handle_full_packet(&g_etw, ts_us, kw, frag, frag_size);
    } else if (is_start) {
        etw_reasm_slot_t *slot = etw_alloc_slot(&g_etw, miniport_if, lower_if, dir_kw, thread_id, proc_idx);
        if (!slot->buf) {
            slot->buf = (uint8_t *)malloc(ETW_REASM_CAP);
        }
        if (slot->buf && frag_size <= ETW_REASM_CAP) {
            memcpy(slot->buf, frag, frag_size);
            slot->len = frag_size;
            slot->miniport_if = miniport_if;
            slot->lower_if = lower_if;
            slot->dir_kw = dir_kw;
            slot->thread_id = thread_id;
            slot->proc_idx = proc_idx;
            slot->kw = kw;
            slot->seq_stamp = ++g_etw.reasm_seq;
            slot->last_ts_us = ts_us;
            slot->active = true;
        } else {
            slot->active = false;
            slot->len = 0;
        }
    } else {
        /* Continuation fragment (!is_start && !is_end) or final fragment (!is_start && is_end) */
        etw_reasm_slot_t *slot = etw_find_slot(&g_etw, miniport_if, lower_if, dir_kw, thread_id, proc_idx);
        if (slot && slot->buf) {
            if (ts_us > slot->last_ts_us && (ts_us - slot->last_ts_us) > 1000000ULL) {
                slot->active = false;
                slot->len = 0;
            } else if (frag_size <= ETW_REASM_CAP - slot->len) {
                memcpy(slot->buf + slot->len, frag, frag_size);
                slot->len += frag_size;
                slot->kw |= kw;
                slot->seq_stamp = ++g_etw.reasm_seq;
                slot->last_ts_us = ts_us;
                if (is_end) {
                    uint32_t full_len = slot->len;
                    uint64_t full_kw = slot->kw;
                    slot->active = false;
                    slot->len = 0;
                    etw_handle_full_packet(&g_etw, ts_us, full_kw, slot->buf, full_len);
                }
            } else {
                slot->active = false;
                slot->len = 0;
            }
        } else if (!is_end) {
            /* Rare provider frame without start/end flags and no matching in-flight slot */
            etw_handle_full_packet(&g_etw, ts_us, kw, frag, frag_size);
        }
    }

    LeaveCriticalSection(&g_etw.lock);
}

static DWORD WINAPI etw_consumer_thread(LPVOID param) {
    TRACEHANDLE h = (TRACEHANDLE)(uintptr_t)param;
    ULONG st = ProcessTrace(&h, 1, NULL, NULL);
    InterlockedExchange(&g_etw.consumer_status, (LONG)st);
    InterlockedExchange(&g_etw.consumer_done, 1);
    return (DWORD)st;
}

static void reset_etw_ctrl_props(EVENT_TRACE_PROPERTIES *p, size_t props_size) {
    memset(p, 0, props_size);
    p->Wnode.BufferSize = (ULONG)props_size;
    p->Wnode.Flags = WNODE_FLAG_TRACED_GUID;
    p->LoggerNameOffset = sizeof(EVENT_TRACE_PROPERTIES);
}

static bool is_fatal_etw_flush_error(ULONG code) {
    return code == ERROR_WMI_INSTANCE_NOT_FOUND ||
           code == ERROR_INVALID_HANDLE ||
           code == ERROR_ACCESS_DENIED;
}

static EVENT_TRACE_PROPERTIES *alloc_etw_props(size_t *out_size) {
    size_t name_bytes = (wcslen(AK_ETW_SESSION_NAME) + 1) * sizeof(wchar_t);
    size_t total = sizeof(EVENT_TRACE_PROPERTIES) + name_bytes + 64;
    EVENT_TRACE_PROPERTIES *p = (EVENT_TRACE_PROPERTIES *)calloc(1, total);
    if (!p) return NULL;
    p->Wnode.BufferSize = (ULONG)total;
    p->Wnode.Flags = WNODE_FLAG_TRACED_GUID;
    p->Wnode.ClientContext = 1;
    p->Wnode.Guid = GUID_AK_ETW_SESSION;
    p->BufferSize = 64;
    p->MinimumBuffers = 8;
    p->MaximumBuffers = 64;
    p->LogFileMode = EVENT_TRACE_REAL_TIME_MODE;
    p->FlushTimer = 1;
    p->LoggerNameOffset = sizeof(EVENT_TRACE_PROPERTIES);
    *out_size = total;
    return p;
}

static uint32_t parse_etw_if_index(const char *iface_arg) {
    if (!iface_arg || !iface_arg[0]) return 0;
    if (_stricmp(iface_arg, "all") == 0 || _stricmp(iface_arg, "etw:all") == 0 || _stricmp(iface_arg, "0") == 0) {
        return 0;
    }
    if (_strnicmp(iface_arg, "etw:", 4) == 0) {
        const char *rest = iface_arg + 4;
        if (is_all_digits(rest)) return (uint32_t)strtoul(rest, NULL, 10);
        return 0;
    }
    if (is_all_digits(iface_arg)) {
        return (uint32_t)strtoul(iface_arg, NULL, 10);
    }
    return 0;
}

static void etw_report_stats(cap_runtime_t *rt) {
    EnterCriticalSection(&g_etw.lock);
    etw_stats_t s = g_etw.stats;
    uint64_t events = g_etw.total_ev1001;
    LeaveCriticalSection(&g_etw.lock);
    snprintf(rt->etw_stats, sizeof(rt->etw_stats),
        "events=%llu ethernet=%llu wifi=%llu wifiNonIPOrUnsupported=%llu ipv4=%llu ipv6=%llu "
        "tcp4=%llu portMatched=%llu crossMediaDuplicates=%llu written=%llu",
        events, s.ethernet, s.wifi, s.unsupported_wifi, s.ipv4, s.ipv6, s.tcp, s.matched, s.duplicate, s.written);
    rt_write_log(rt, "ETW stats: %s", rt->etw_stats);
}

static int run_etw_capture(
    const char *iface_arg,
    const char *ports_spec,
    const char *bpf_filter,
    const char *out_path_u8,
    const char *stop_file_u8,
    const char *hotkey_file_u8,
    const char *fg_flag_u8,
    const char *esc_flag_u8,
    cap_runtime_t *rt,
    uint64_t max_packets,
    uint64_t duration_ms,
    bool quiet,
    const char *fallback_reason,
    const char *loopback_mode,
    const char *proxy_proc,
    DWORD proxy_pid
) {
    wchar_t *stop_w = stop_file_u8 ? utf8_to_wide(stop_file_u8) : NULL;
    bool admin = is_process_admin();
    uint32_t filter_if = parse_etw_if_index(iface_arg);

    rt_write_log(rt, "ak-cap %s starting ETW backend (pid=%lu, admin=%d, ifIndex=%u, reason=%s, loopback=%s)",
                 AK_CAP_VERSION, (unsigned long)GetCurrentProcessId(), admin ? 1 : 0,
                 filter_if, fallback_reason ? fallback_reason : "selected",
                 loopback_mode ? loopback_mode : "auto");

    if (stop_w && file_exists_w(stop_w)) {
        rt_write_log(rt, "stop already requested before start");
        DeleteFileW(stop_w);
        rt_write_status(rt, "stopped", "cancelled before start");
        free(stop_w);
        return 0;
    }

    if (!is_etw_ndiscap_present()) {
        const char *msg = "系统缺少原生抓包组件 ndiscap.sys，请安装 Npcap 驱动";
        fprintf(stderr, "ak-cap: %s\n", msg);
        rt_write_log(rt, "failed: %s", msg);
        rt_write_status(rt, "error", msg);
        free(stop_w);
        return 1;
    }

    rt_write_status(rt, "starting", "正在启动 Windows 原生免驱动抓包");

    wchar_t *out_w = utf8_to_wide(out_path_u8);
    if (!out_w) {
        fprintf(stderr, "ak-cap: invalid output path\n");
        rt_write_log(rt, "failed: invalid output path");
        rt_write_status(rt, "error", "输出路径无效");
        free(stop_w);
        return 1;
    }

    FILE *fp = _wfsopen(out_w, L"wb", _SH_DENYNO);
    if (!fp) {
        char detail[320];
        snprintf(detail, sizeof(detail), "无法创建抓包文件 (errno=%d)", errno);
        fprintf(stderr, "ak-cap: cannot open output file '%s' (errno=%d)\n", out_path_u8, errno);
        rt_write_log(rt, "failed: %s", detail);
        rt_write_status(rt, "error", detail);
        free(out_w);
        free(stop_w);
        return 1;
    }

    const uint16_t linktype = 101U; /* DLT_RAW (IPv4) */
    if (!write_pcapng_header_ex(fp, linktype, false, 0U, AK_SNAPLEN)) {
        fprintf(stderr, "ak-cap: failed to write pcapng header\n");
        rt_write_log(rt, "failed: write pcapng header");
        rt_write_status(rt, "error", "写入 pcapng 文件头失败");
        fclose(fp);
        free(out_w);
        free(stop_w);
        return 1;
    }

    size_t props_size = 0;
    EVENT_TRACE_PROPERTIES *props = alloc_etw_props(&props_size);
    EVENT_TRACE_PROPERTIES *ctrl_props = alloc_etw_props(&props_size);
    if (!props || !ctrl_props) {
        fprintf(stderr, "ak-cap: out of memory\n");
        rt_write_log(rt, "failed: OOM allocating ETW properties");
        rt_write_status(rt, "error", "内存不足");
        fclose(fp);
        free(props);
        free(ctrl_props);
        free(out_w);
        free(stop_w);
        return 1;
    }

    /* Clean any stale session left by a previous crash */
    ControlTraceW(0, AK_ETW_SESSION_NAME, ctrl_props, EVENT_TRACE_CONTROL_STOP);

    TRACEHANDLE session = 0;
    ULONG st = StartTraceW(&session, AK_ETW_SESSION_NAME, props);
    if (st != ERROR_SUCCESS) {
        char detail[320];
        if (st == ERROR_ACCESS_DENIED) {
            snprintf(detail, sizeof(detail), "启动原生抓包需要管理员权限 (win32=%lu)", (unsigned long)st);
        } else {
            snprintf(detail, sizeof(detail), "启动 Windows 原生抓包会话失败 (win32=%lu)", (unsigned long)st);
        }
        fprintf(stderr, "ak-cap: StartTraceW failed (win32=%lu)\n", (unsigned long)st);
        rt_write_log(rt, "failed: %s", detail);
        rt_write_status(rt, "error", detail);
        fclose(fp);
        free(props);
        free(ctrl_props);
        free(out_w);
        free(stop_w);
        return 1;
    }

    st = EnableTraceEx2(
        session,
        &GUID_NDIS_PKTCAP,
        EVENT_CONTROL_CODE_ENABLE_PROVIDER,
        TRACE_LEVEL_INFORMATION,
        0xFFFFFFFFFFFFFFFFULL,
        0,
        0,
        NULL
    );
    if (st != ERROR_SUCCESS) {
        char detail[320];
        snprintf(detail, sizeof(detail), "启用原生抓包引擎失败 (win32=%lu)", (unsigned long)st);
        fprintf(stderr, "ak-cap: EnableTraceEx2 failed (win32=%lu)\n", (unsigned long)st);
        reset_etw_ctrl_props(ctrl_props, props_size);
        ControlTraceW(session, NULL, ctrl_props, EVENT_TRACE_CONTROL_STOP);
        rt_write_log(rt, "failed: %s", detail);
        rt_write_status(rt, "error", detail);
        fclose(fp);
        free(props);
        free(ctrl_props);
        free(out_w);
        free(stop_w);
        return 1;
    }

    ak_pcap_writer_t writer;
    pcap_writer_init(&writer, fp, 48ULL, max_packets);

    memset(&g_etw, 0, sizeof(g_etw));
    InitializeCriticalSection(&g_etw.lock);
    g_etw.writer = &writer;
    g_etw.filter_if_index = filter_if;
    port_filter_parse(&g_etw.ports, ports_spec, bpf_filter);

    EVENT_TRACE_LOGFILEW logf;
    memset(&logf, 0, sizeof(logf));
    logf.LoggerName = (LPWSTR)AK_ETW_SESSION_NAME;
    logf.ProcessTraceMode = PROCESS_TRACE_MODE_REAL_TIME | PROCESS_TRACE_MODE_EVENT_RECORD;
    logf.EventRecordCallback = on_etw_record;
    logf.BufferCallback = on_etw_buffer;

    TRACEHANDLE consumer = OpenTraceW(&logf);
    if (consumer == INVALID_PROCESSTRACE_HANDLE) {
        DWORD err = GetLastError();
        char detail[320];
        snprintf(detail, sizeof(detail), "打开原生抓包流失败 (win32=%lu)", (unsigned long)err);
        fprintf(stderr, "ak-cap: OpenTraceW failed (win32=%lu)\n", (unsigned long)err);
        EnableTraceEx2(session, &GUID_NDIS_PKTCAP, EVENT_CONTROL_CODE_DISABLE_PROVIDER, 0, 0, 0, 0, NULL);
        reset_etw_ctrl_props(ctrl_props, props_size);
        ControlTraceW(session, NULL, ctrl_props, EVENT_TRACE_CONTROL_STOP);
        rt_write_log(rt, "failed: %s", detail);
        rt_write_status(rt, "error", detail);
        DeleteCriticalSection(&g_etw.lock);
        pcap_writer_close(&writer, true);
        free(props);
        free(ctrl_props);
        free(out_w);
        free(stop_w);
        return 1;
    }

    HANDLE th = CreateThread(NULL, 0, etw_consumer_thread, (LPVOID)(uintptr_t)consumer, 0, NULL);
    if (!th) {
        CloseTrace(consumer);
        EnableTraceEx2(session, &GUID_NDIS_PKTCAP, EVENT_CONTROL_CODE_DISABLE_PROVIDER, 0, 0, 0, 0, NULL);
        reset_etw_ctrl_props(ctrl_props, props_size);
        ControlTraceW(session, NULL, ctrl_props, EVENT_TRACE_CONTROL_STOP);
        rt_write_log(rt, "failed: CreateThread failed");
        rt_write_status(rt, "error", "创建原生抓包线程失败");
        DeleteCriticalSection(&g_etw.lock);
        pcap_writer_close(&writer, true);
        free(props);
        free(ctrl_props);
        free(out_w);
        free(stop_w);
        return 1;
    }

    ak_loopback_sidecar_t sidecar;
    loopback_sidecar_start(&sidecar, &writer, NULL, rt, 0U, loopback_mode, proxy_proc, proxy_pid);
    rt->loopback_kind = sidecar.resolved_kind;

    ak_hotkeys_t hotkeys;
    hotkeys_init(&hotkeys, hotkey_file_u8, fg_flag_u8, esc_flag_u8, rt);

    char run_detail[224];
    snprintf(run_detail, sizeof(run_detail), "ak-cap pid=%lu (backend=etw, linktype=%u, ifIndex=%u, loopback=%s)",
             (unsigned long)GetCurrentProcessId(), (unsigned)linktype, filter_if, sidecar.resolved_kind);
    rt_write_log(rt, "running: %s loopbackNote=[%s] ports=[%s] filter=[%s] hotkeys=%d -> %s",
                 run_detail,
                 sidecar.init_note,
                 ports_spec ? ports_spec : "",
                 bpf_filter ? bpf_filter : "",
                 hotkeys.enabled ? 1 : 0,
                 out_path_u8);
    rt_write_status(rt, "running", run_detail);

    if (!quiet) {
        fprintf(stderr, "Capturing via Windows native ETW (ifIndex=%u, linktype=%u, loopback=%s)\n",
                filter_if, (unsigned)linktype, sidecar.resolved_kind);
        fflush(stderr);
    }

    SetConsoleCtrlHandler(on_console_ctrl, TRUE);

    ULONGLONG start_tick = GetTickCount64();
    ULONGLONG last_flush_tick = start_tick;
    bool stats_reported = false;
    const ULONGLONG FLUSH_INTERVAL_MS = 40ULL;
    char runtime_fail[256] = {0};
    int flush_err_streak = 0;

    while (!InterlockedCompareExchange(&g_stop_requested, 0, 0)) {
        ULONGLONG now_tick = GetTickCount64();
        hotkeys_poll(&hotkeys, now_tick);
        loopback_sidecar_poll_proxy(&sidecar, rt, run_detail);
        /* One early snapshot for users who share the app log before stopping. */
        if (!stats_reported && now_tick - start_tick >= 90000ULL) {
            stats_reported = true;
            etw_report_stats(rt);
            rt_write_status(rt, "running", run_detail);
        }

        if (InterlockedCompareExchange(&g_etw.consumer_done, 0, 0) != 0) {
            if (InterlockedCompareExchange(&g_stop_requested, 0, 0) != 0) {
                break;
            }
            ULONG cst = (ULONG)InterlockedCompareExchange(&g_etw.consumer_status, 0, 0);
            snprintf(runtime_fail, sizeof(runtime_fail), "Windows 原生抓包流提前终止 (win32=%lu)", (unsigned long)cst);
            rt_write_log(rt, "failed: %s", runtime_fail);
            break;
        }

        if (stop_w && file_exists_w(stop_w)) {
            EnterCriticalSection(&writer.lock);
            uint64_t pkts_now = writer.written;
            uint64_t lb_now = writer.loopback_written;
            LeaveCriticalSection(&writer.lock);
            rt_write_log(rt, "stop requested (backend=etw, pkts=%llu, loopbackPkts=%llu)",
                         (unsigned long long)pkts_now, (unsigned long long)lb_now);
            break;
        }
        if (duration_ms > 0 && (now_tick - start_tick) >= duration_ms) {
            break;
        }
        if ((now_tick - last_flush_tick) >= FLUSH_INTERVAL_MS) {
            last_flush_tick = now_tick;
            reset_etw_ctrl_props(ctrl_props, props_size);
            ULONG fl = ControlTraceW(session, NULL, ctrl_props, EVENT_TRACE_CONTROL_FLUSH);
            if (fl == ERROR_SUCCESS || fl == ERROR_MORE_DATA) {
                flush_err_streak = 0;
            } else if (is_fatal_etw_flush_error(fl)) {
                snprintf(runtime_fail, sizeof(runtime_fail), "Windows 原生抓包会话中断 (win32=%lu)", (unsigned long)fl);
                rt_write_log(rt, "failed: %s", runtime_fail);
                break;
            } else {
                flush_err_streak++;
                if (flush_err_streak == 1) {
                    rt_write_log(rt, "warn: transient ETW flush error (win32=%lu), retrying", (unsigned long)fl);
                }
                if (flush_err_streak >= 5) {
                    snprintf(runtime_fail, sizeof(runtime_fail), "Windows 原生抓包刷盘连续失败 (win32=%lu)", (unsigned long)fl);
                    rt_write_log(rt, "failed: %s", runtime_fail);
                    break;
                }
            }
        }
        Sleep(20);
    }

    SetConsoleCtrlHandler(on_console_ctrl, FALSE);

    /* Stop loopback sidecar cleanly while writer is still alive */
    LONG dropped_noise = InterlockedCompareExchange(&sidecar.tracker.dropped_noise_flows, 0, 0);
    loopback_sidecar_stop(&sidecar);

    /* Deterministic drain: disable provider & stop session first so ProcessTrace flushes trailing buffers to EOF cleanly */
    EnableTraceEx2(session, &GUID_NDIS_PKTCAP, EVENT_CONTROL_CODE_DISABLE_PROVIDER, 0, 0, 0, 0, NULL);
    reset_etw_ctrl_props(ctrl_props, props_size);
    ULONG stop_rc = ControlTraceW(session, NULL, ctrl_props, EVENT_TRACE_CONTROL_STOP);
    ULONG events_lost = (stop_rc == ERROR_SUCCESS) ? ctrl_props->EventsLost : 0;
    ULONG rt_bufs_lost = (stop_rc == ERROR_SUCCESS) ? ctrl_props->RealTimeBuffersLost : 0;

    DWORD wait_rc = WaitForSingleObject(th, 1500);
    if (wait_rc != WAIT_OBJECT_0) {
        InterlockedExchange(&g_stop_requested, 1);
        CloseTrace(consumer);
        consumer = INVALID_PROCESSTRACE_HANDLE;
        wait_rc = WaitForSingleObject(th, 3500);
    }
    if (consumer != INVALID_PROCESSTRACE_HANDLE) {
        CloseTrace(consumer);
    }
    CloseHandle(th);

    hotkeys_cleanup(&hotkeys);

    etw_report_stats(rt);
    EnterCriticalSection(&g_etw.lock);
    uint64_t total_ev1001 = g_etw.total_ev1001;
    g_etw.writer = NULL;
    if (wait_rc == WAIT_OBJECT_0) {
        for (int i = 0; i < ETW_REASM_SLOTS; i++) {
            free(g_etw.slots[i].buf);
            g_etw.slots[i].buf = NULL;
            g_etw.slots[i].active = false;
        }
    }
    LeaveCriticalSection(&g_etw.lock);

    EnterCriticalSection(&writer.lock);
    bool write_failed = writer.write_failed;
    uint64_t written = writer.written;
    uint64_t lb_written = writer.loopback_written;
    uint64_t bytes_written = writer.bytes_written;
    LeaveCriticalSection(&writer.lock);
    pcap_writer_close(&writer, wait_rc == WAIT_OBJECT_0);

    if (wait_rc == WAIT_OBJECT_0) {
        DeleteCriticalSection(&g_etw.lock);
    } else {
        rt_write_log(rt, "warn: ETW consumer thread did not exit within 5000ms (wait=%lu)", (unsigned long)wait_rc);
    }

    if (stop_w) DeleteFileW(stop_w);

    double mb = (double)bytes_written / (1024.0 * 1024.0);
    int exit_code = (write_failed || runtime_fail[0]) ? 1 : 0;
    if (write_failed) {
        char msg[256];
        snprintf(msg, sizeof(msg), "写入 pcapng 失败（battle.pcapng %.1f MB）", mb);
        rt_write_log(rt, "failed: %s", msg);
        rt_write_status(rt, "error", msg);
    } else if (runtime_fail[0]) {
        char msg[320];
        snprintf(msg, sizeof(msg), "%s（battle.pcapng %.1f MB）", runtime_fail, mb);
        rt_write_log(rt, "failed: %s (eventsLost=%lu rtBufLost=%lu)", msg, (unsigned long)events_lost, (unsigned long)rt_bufs_lost);
        rt_write_status(rt, "error", msg);
    } else {
        char msg[224];
        snprintf(msg, sizeof(msg), "battle.pcapng %.1f MB (%llu pkts, backend=etw)", mb, (unsigned long long)written);
        rt_write_log(rt, "done: %s (totalEv1001=%llu, loopbackPkts=%llu, droppedNoise=%ld, localProxy=%s, eventsLost=%lu, rtBufLost=%lu)",
                     msg, (unsigned long long)total_ev1001, (unsigned long long)lb_written, (long)dropped_noise,
                     rt->local_proxy[0] ? rt->local_proxy : "none",
                     (unsigned long)events_lost, (unsigned long)rt_bufs_lost);
        rt_write_status(rt, "stopped", msg);
    }

    free(props);
    free(ctrl_props);
    free(out_w);
    free(stop_w);
    return exit_code;
}

/* -------------------- Npcap Subcommands -------------------- */

static int cmd_list_interfaces(const wpcap_api_t *api) {
    char errbuf[PCAP_ERRBUF_SIZE] = {0};
    ak_pcap_if_t *alldevs = NULL;
    if (api->findalldevs(&alldevs, errbuf) != 0) {
        fprintf(stderr, "ak-cap: pcap_findalldevs failed: %s\n", errbuf);
        return 1;
    }
    adapter_map_t map;
    adapter_map_load(&map);

    int idx = 1;
    for (ak_pcap_if_t *d = alldevs; d; d = d->next, idx++) {
        const char *friendly = adapter_map_find(&map, d->name);
        if (friendly && friendly[0]) {
            printf("%d. %s (%s)\n", idx, d->name ? d->name : "", friendly);
        } else if (d->description && d->description[0]) {
            char *desc_u8 = acp_to_utf8(d->description);
            printf("%d. %s (%s)\n", idx, d->name ? d->name : "", desc_u8 ? desc_u8 : d->description);
            free(desc_u8);
        } else {
            printf("%d. %s\n", idx, d->name ? d->name : "");
        }
    }
    fflush(stdout);
    adapter_map_free(&map);
    api->freealldevs(alldevs);
    return 0;
}

static char *resolve_device_name(const wpcap_api_t *api, const char *iface_arg, char *err, size_t err_cap) {
    char errbuf[PCAP_ERRBUF_SIZE] = {0};
    ak_pcap_if_t *alldevs = NULL;
    if (api->findalldevs(&alldevs, errbuf) != 0) {
        snprintf(err, err_cap, "pcap_findalldevs failed: %s", errbuf);
        return NULL;
    }

    char *result = NULL;
    if (is_all_digits(iface_arg)) {
        int want = atoi(iface_arg);
        int idx = 1;
        for (ak_pcap_if_t *d = alldevs; d; d = d->next, idx++) {
            if (idx == want && d->name) {
                result = _strdup(d->name);
                break;
            }
        }
        if (!result) {
            snprintf(err, err_cap, "interface index %d out of range", want);
        }
    } else {
        for (ak_pcap_if_t *d = alldevs; d; d = d->next) {
            if (d->name && _stricmp(d->name, iface_arg) == 0) {
                result = _strdup(d->name);
                break;
            }
        }
        if (!result) {
            /* Fall back to passing the raw device name directly */
            result = _strdup(iface_arg);
        }
    }

    api->freealldevs(alldevs);
    return result;
}

static int run_npcap_capture(
    const wpcap_api_t *api,
    const char *iface_arg,
    const char *ports_spec,
    const char *bpf_filter,
    const char *out_path_u8,
    const char *stop_file_u8,
    const char *hotkey_file_u8,
    const char *fg_flag_u8,
    const char *esc_flag_u8,
    cap_runtime_t *rt,
    uint64_t max_packets,
    uint64_t duration_ms,
    bool quiet,
    bool allow_etw_fallback,
    const char *loopback_mode,
    const char *proxy_proc,
    DWORD proxy_pid
) {
    wchar_t *stop_w = stop_file_u8 ? utf8_to_wide(stop_file_u8) : NULL;
    bool admin = is_process_admin();
    rt_write_log(rt, "ak-cap %s started (backend=npcap, pid=%lu, admin=%d, iface=%s, loopback=%s)",
                 AK_CAP_VERSION, (unsigned long)GetCurrentProcessId(), admin ? 1 : 0, iface_arg,
                 loopback_mode ? loopback_mode : "auto");

    if (stop_w && file_exists_w(stop_w)) {
        rt_write_log(rt, "stop already requested before start");
        DeleteFileW(stop_w);
        rt_write_status(rt, "stopped", "cancelled before start");
        free(stop_w);
        return 0;
    }

    rt_write_status(rt, "starting", "正在打开网卡抓包");

    char err[512] = {0};
    char *dev_name = resolve_device_name(api, iface_arg, err, sizeof(err));
    if (!dev_name) {
        if (allow_etw_fallback && is_etw_ndiscap_present()) {
            rt_write_log(rt, "npcap resolve failed (%s); falling back to Windows native ETW", err);
            free(stop_w);
            return run_etw_capture("etw:all", ports_spec, bpf_filter, out_path_u8, stop_file_u8,
                                   hotkey_file_u8, fg_flag_u8, esc_flag_u8, rt, max_packets, duration_ms, quiet, err,
                                   loopback_mode, proxy_proc, proxy_pid);
        }
        fprintf(stderr, "ak-cap: %s\n", err);
        rt_write_log(rt, "failed: %s", err);
        rt_write_status(rt, "error", err);
        free(stop_w);
        return 1;
    }
    rt_write_log(rt, "resolved device=%s", dev_name);

    int read_timeout_ms = (hotkey_file_u8 && hotkey_file_u8[0]) ? 25 : 100;
    char pcap_err[PCAP_ERRBUF_SIZE] = {0};
    /* 本机游戏流量无需混杂模式，优先以 promisc=0 打开以兼容无线/虚拟网卡并减少安全软件敏感度 */
    int used_promisc = 0;
    pcap_t *handle = api->open_live(dev_name, AK_SNAPLEN, 0, read_timeout_ms, pcap_err);
    if (!handle) {
        char fallback_err[PCAP_ERRBUF_SIZE] = {0};
        handle = api->open_live(dev_name, AK_SNAPLEN, 1, read_timeout_ms, fallback_err);
        if (handle) {
            used_promisc = 1;
            rt_write_log(rt, "non-promisc open failed (%s); fallback promisc=1 succeeded", pcap_err);
        } else {
            char detail[640];
            if (strcmp(pcap_err, fallback_err) == 0) {
                snprintf(detail, sizeof(detail), "打开网卡失败: %s", pcap_err);
            } else {
                snprintf(detail, sizeof(detail), "打开网卡失败: %s (混杂回退: %s)", pcap_err, fallback_err);
            }
            if (allow_etw_fallback && is_etw_ndiscap_present()) {
                rt_write_log(rt, "npcap open_live failed (%s); falling back to Windows native ETW", detail);
                free(dev_name);
                free(stop_w);
                return run_etw_capture("etw:all", ports_spec, bpf_filter, out_path_u8, stop_file_u8,
                                       hotkey_file_u8, fg_flag_u8, esc_flag_u8, rt, max_packets, duration_ms, quiet, detail,
                                       loopback_mode, proxy_proc, proxy_pid);
            }
            fprintf(stderr, "ak-cap: failed to open '%s': %s\n", dev_name, detail);
            rt_write_log(rt, "failed: %s", detail);
            rt_write_status(rt, "error", detail);
            free(dev_name);
            free(stop_w);
            return 1;
        }
    }
    if (api->setmintocopy) {
        api->setmintocopy(handle, 1);
    }

    int dlt = api->datalink(handle);
    uint16_t linktype = (dlt >= 0 && dlt <= 0xffff) ? (uint16_t)dlt : 1U;
    bool primary_is_loopback = (linktype == 0U) || (strstr(dev_name, "NPF_Loopback") != NULL);
    bool want_sidecar = !primary_is_loopback && (!loopback_mode || _stricmp(loopback_mode, "off") != 0);
    char *effective_filter = NULL;

    if (bpf_filter && bpf_filter[0]) {
        ak_bpf_program_t prog = {0};
        bool compiled = false;

        /* 以太网（DLT_EN10MB=1）下自动兼容 PPPoE 拨号封装（EtherType 0x8864），同时保留普通 IPv4 匹配 */
        if (linktype == 1U && strstr(bpf_filter, "pppoes") == NULL) {
            size_t flen = strlen(bpf_filter);
            size_t cap_len = flen * 2 + 32;
            char *pppoe_expr = (char *)malloc(cap_len);
            if (pppoe_expr) {
                snprintf(pppoe_expr, cap_len, "(%s) or (pppoes and (%s))", bpf_filter, bpf_filter);
                if (api->compile(handle, &prog, pppoe_expr, 1, PCAP_NETMASK_UNKNOWN) == 0) {
                    compiled = true;
                    effective_filter = pppoe_expr;
                } else {
                    free(pppoe_expr);
                }
            }
        }

        if (!compiled) {
            if (api->compile(handle, &prog, bpf_filter, 1, PCAP_NETMASK_UNKNOWN) != 0) {
                char detail[512];
                snprintf(detail, sizeof(detail), "BPF 过滤规则无效: %s", api->geterr(handle));
                fprintf(stderr, "ak-cap: invalid BPF filter '%s': %s\n", bpf_filter, api->geterr(handle));
                rt_write_log(rt, "failed: %s", detail);
                rt_write_status(rt, "error", detail);
                api->close(handle);
                free(dev_name);
                free(stop_w);
                return 1;
            }
            effective_filter = _strdup(bpf_filter);
        }

        if (api->setfilter(handle, &prog) != 0) {
            char detail[512];
            snprintf(detail, sizeof(detail), "设置 BPF 过滤器失败: %s", api->geterr(handle));
            fprintf(stderr, "ak-cap: pcap_setfilter failed: %s\n", api->geterr(handle));
            rt_write_log(rt, "failed: %s", detail);
            rt_write_status(rt, "error", detail);
            api->freecode(&prog);
            free(effective_filter);
            api->close(handle);
            free(dev_name);
            free(stop_w);
            return 1;
        }
        api->freecode(&prog);
    }

    wchar_t *out_w = utf8_to_wide(out_path_u8);
    if (!out_w) {
        fprintf(stderr, "ak-cap: invalid output path\n");
        rt_write_log(rt, "failed: invalid output path");
        rt_write_status(rt, "error", "输出路径无效");
        free(effective_filter);
        api->close(handle);
        free(dev_name);
        free(stop_w);
        return 1;
    }

    FILE *fp = _wfsopen(out_w, L"wb", _SH_DENYNO);
    if (!fp) {
        char detail[320];
        snprintf(detail, sizeof(detail), "无法创建抓包文件 (errno=%d)", errno);
        fprintf(stderr, "ak-cap: cannot open output file '%s' (errno=%d)\n", out_path_u8, errno);
        rt_write_log(rt, "failed: %s", detail);
        rt_write_status(rt, "error", detail);
        free(effective_filter);
        free(out_w);
        free(stop_w);
        api->close(handle);
        free(dev_name);
        return 1;
    }

    uint64_t initial_bytes = want_sidecar ? 68ULL : 48ULL;
    if (!write_pcapng_header_ex(fp, linktype, want_sidecar, 101U, AK_SNAPLEN)) {
        fprintf(stderr, "ak-cap: failed to write pcapng header\n");
        rt_write_log(rt, "failed: write pcapng header");
        rt_write_status(rt, "error", "写入 pcapng 文件头失败");
        fclose(fp);
        free(effective_filter);
        free(out_w);
        free(stop_w);
        api->close(handle);
        free(dev_name);
        return 1;
    }

    ak_pcap_writer_t writer;
    pcap_writer_init(&writer, fp, initial_bytes, max_packets);

    ak_loopback_sidecar_t sidecar;
    memset(&sidecar, 0, sizeof(sidecar));
    if (want_sidecar) {
        loopback_sidecar_start(&sidecar, &writer, api, rt, 1U, loopback_mode, proxy_proc, proxy_pid);
        rt->loopback_kind = sidecar.resolved_kind;
    } else {
        rt->loopback_kind = primary_is_loopback ? "primary" : "off";
        snprintf(sidecar.resolved_kind, sizeof(sidecar.resolved_kind), "%s", rt->loopback_kind);
        snprintf(sidecar.init_note, sizeof(sidecar.init_note), "%s", primary_is_loopback ? "primary-is-loopback" : "disabled");
    }

    ak_hotkeys_t hotkeys;
    hotkeys_init(&hotkeys, hotkey_file_u8, fg_flag_u8, esc_flag_u8, rt);

    char run_detail[224];
    snprintf(run_detail, sizeof(run_detail), "ak-cap pid=%lu (backend=npcap, linktype=%u, promisc=%d, loopback=%s)",
             (unsigned long)GetCurrentProcessId(), (unsigned)linktype, used_promisc, sidecar.resolved_kind);
    rt_write_log(rt, "running: %s loopbackNote=[%s] filter=[%s] hotkeys=%d -> %s",
                 run_detail, sidecar.init_note, effective_filter ? effective_filter : "", hotkeys.enabled ? 1 : 0, out_path_u8);
    free(effective_filter);
    effective_filter = NULL;
    rt_write_status(rt, "running", run_detail);

    if (!quiet) {
        fprintf(stderr, "Capturing on '%s' (backend=npcap, linktype=%u, promisc=%d, loopback=%s)\n",
                dev_name, (unsigned)linktype, used_promisc, sidecar.resolved_kind);
        fflush(stderr);
    }

    active_handle_lock_init();
    EnterCriticalSection(&g_active_handle_lock);
    g_active_handle = handle;
    LeaveCriticalSection(&g_active_handle_lock);
    SetConsoleCtrlHandler(on_console_ctrl, TRUE);

    ULONGLONG start_tick = GetTickCount64();
    int exit_code = 0;
    char fail_detail[512] = {0};

    while (!InterlockedCompareExchange(&g_stop_requested, 0, 0)) {
        ULONGLONG now_tick = GetTickCount64();
        hotkeys_poll(&hotkeys, now_tick);
        if (want_sidecar) {
            loopback_sidecar_poll_proxy(&sidecar, rt, run_detail);
        }

        if (stop_w && file_exists_w(stop_w)) {
            EnterCriticalSection(&writer.lock);
            uint64_t pkts_now = writer.written;
            uint64_t lb_now = writer.loopback_written;
            LeaveCriticalSection(&writer.lock);
            rt_write_log(rt, "stop requested (pkts=%llu, loopbackPkts=%llu)",
                         (unsigned long long)pkts_now, (unsigned long long)lb_now);
            break;
        }
        if (duration_ms > 0 && (now_tick - start_tick) >= duration_ms) {
            break;
        }
        ak_pcap_pkthdr_t *pkthdr = NULL;
        const uint8_t *pktdata = NULL;
        int rc = api->next_ex(handle, &pkthdr, &pktdata);
        if (rc == 1 && pkthdr && pktdata) {
            uint64_t ts_us = (uint64_t)(uint32_t)pkthdr->ts.tv_sec * 1000000ULL
                           + (uint64_t)(uint32_t)pkthdr->ts.tv_usec;
            if (!pcap_writer_write(&writer, 0U, ts_us, pkthdr->caplen, pkthdr->len, pktdata, false)) {
                snprintf(fail_detail, sizeof(fail_detail), "写入 pcapng 失败");
                fprintf(stderr, "ak-cap: write error\n");
                exit_code = 1;
                break;
            }
        } else if (rc == 0) {
            /* read timeout (25-100ms), loop to check hotkeys, stop-file and duration */
            continue;
        } else if (rc == -2) {
            /* pcap_breakloop */
            break;
        } else {
            snprintf(fail_detail, sizeof(fail_detail), "抓包读取中断: %s", api->geterr(handle));
            fprintf(stderr, "ak-cap: capture error: %s\n", api->geterr(handle));
            exit_code = 1;
            break;
        }
    }

    SetConsoleCtrlHandler(on_console_ctrl, FALSE);
    EnterCriticalSection(&g_active_handle_lock);
    g_active_handle = NULL;
    LeaveCriticalSection(&g_active_handle_lock);
    LONG dropped_noise = 0;
    if (want_sidecar) {
        dropped_noise = InterlockedCompareExchange(&sidecar.tracker.dropped_noise_flows, 0, 0);
        loopback_sidecar_stop(&sidecar);
    }
    hotkeys_cleanup(&hotkeys);

    EnterCriticalSection(&writer.lock);
    bool write_failed = writer.write_failed;
    uint64_t written = writer.written;
    uint64_t lb_written = writer.loopback_written;
    uint64_t bytes_written = writer.bytes_written;
    LeaveCriticalSection(&writer.lock);
    pcap_writer_close(&writer, true);
    if (stop_w) DeleteFileW(stop_w);

    if (write_failed && !fail_detail[0]) {
        snprintf(fail_detail, sizeof(fail_detail), "写入 pcapng 失败");
        exit_code = 1;
    }

    double mb = (double)bytes_written / (1024.0 * 1024.0);
    if (fail_detail[0]) {
        char msg[600];
        snprintf(msg, sizeof(msg), "%s（battle.pcapng %.1f MB）", fail_detail, mb);
        rt_write_log(rt, "failed: %s", msg);
        rt_write_status(rt, "error", msg);
    } else {
        char msg[224];
        snprintf(msg, sizeof(msg), "battle.pcapng %.1f MB (%llu pkts, backend=npcap)", mb, (unsigned long long)written);
        rt_write_log(rt, "done: %s (loopbackPkts=%llu, droppedNoise=%ld, localProxy=%s)",
                     msg, (unsigned long long)lb_written, (long)dropped_noise,
                     rt->local_proxy[0] ? rt->local_proxy : "none");
        rt_write_status(rt, "stopped", msg);
    }

    free(out_w);
    free(stop_w);
    api->close(handle);
    free(dev_name);
    return exit_code;
}

/* -------------------- Entry point (UTF-16 argv -> UTF-8) -------------------- */

static void print_usage(void) {
    fprintf(stderr,
        "ak-cap " AK_CAP_VERSION " - Lightweight Npcap + Windows Native ETW + Local Proxy Loopback capturer for arknights-live\n"
        "Usage:\n"
        "  ak-cap -D\n"
        "  ak-cap --net-info\n"
        "  ak-cap [-i <index|device|etw:all|etw:ifIndex>] [-f <bpf>] [--ports <spec>]\n"
        "         [--backend <auto|npcap|etw>] [--loopback <auto|raw|npcap|off>]\n"
        "         [--proxy-proc <exeName>] [--proxy-pid <pid>] -w <out.pcapng>\n"
        "         [-c <count>] [-a duration:<sec>] [--stop-file <path>] [--status-file <path>]\n"
        "         [--log-file <path>] [--tag <tag>] [--hotkey-file <path>]\n"
        "         [--fg-flag-file <path>] [--esc-flag-file <path>] [-q]\n"
        "  ak-cap --elevate [--parent-hwnd <hwnd>] <child-args...>\n"
        "  ak-cap --is-admin\n"
        "  ak-cap --version\n"
    );
}

int main(void) {
    SetConsoleOutputCP(CP_UTF8);
    _setmode(_fileno(stdout), _O_BINARY);

    int wargc = 0;
    LPWSTR *wargv = CommandLineToArgvW(GetCommandLineW(), &wargc);
    if (!wargv || wargc <= 0) return 1;

    /* Fast path: commands that never need wpcap.dll */
    for (int i = 1; i < wargc; i++) {
        if (wcscmp(wargv[i], L"--elevate") == 0) {
            int erc = cmd_elevate(wargc, wargv);
            LocalFree(wargv);
            return erc;
        }
        if (wcscmp(wargv[i], L"--is-admin") == 0) {
            printf("%d\n", is_process_admin() ? 1 : 0);
            fflush(stdout);
            LocalFree(wargv);
            return 0;
        }
        if (wcscmp(wargv[i], L"--net-info") == 0) {
            int nrc = cmd_net_info();
            LocalFree(wargv);
            return nrc;
        }
    }

    char **argv = (char **)calloc((size_t)wargc, sizeof(char *));
    if (!argv) {
        LocalFree(wargv);
        return 1;
    }
    for (int i = 0; i < wargc; i++) {
        argv[i] = wide_to_utf8(wargv[i]);
    }
    LocalFree(wargv);

    bool list_mode = false;
    bool version_mode = false;
    bool quiet = false;
    const char *iface = NULL;
    const char *filter = NULL;
    const char *ports_spec = NULL;
    const char *backend = "auto";
    const char *loopback_mode = "auto";
    const char *proxy_proc = "Arknights.exe";
    DWORD proxy_pid = 0;
    const char *out_path = NULL;
    const char *stop_file = NULL;
    const char *status_file = NULL;
    const char *log_file = NULL;
    const char *tag = NULL;
    const char *hotkey_file = NULL;
    const char *fg_flag_file = NULL;
    const char *esc_flag_file = NULL;
    uint64_t max_packets = 0;
    uint64_t duration_ms = 0;

    int rc = 0;
    for (int i = 1; i < wargc; i++) {
        const char *a = argv[i];
        if (strcmp(a, "-D") == 0) {
            list_mode = true;
        } else if (strcmp(a, "--version") == 0 || strcmp(a, "-v") == 0) {
            version_mode = true;
        } else if (strcmp(a, "-q") == 0) {
            quiet = true;
        } else if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) {
            print_usage();
            goto cleanup;
        } else if (strcmp(a, "-i") == 0 && i + 1 < wargc) {
            iface = argv[++i];
        } else if (strcmp(a, "-f") == 0 && i + 1 < wargc) {
            filter = argv[++i];
        } else if (strcmp(a, "--ports") == 0 && i + 1 < wargc) {
            ports_spec = argv[++i];
        } else if (strcmp(a, "--backend") == 0 && i + 1 < wargc) {
            backend = argv[++i];
        } else if (strcmp(a, "--loopback") == 0 && i + 1 < wargc) {
            loopback_mode = argv[++i];
        } else if (strcmp(a, "--no-loopback") == 0) {
            loopback_mode = "off";
        } else if (strcmp(a, "--proxy-proc") == 0 && i + 1 < wargc) {
            proxy_proc = argv[++i];
        } else if (strcmp(a, "--proxy-pid") == 0 && i + 1 < wargc) {
            proxy_pid = (DWORD)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(a, "-w") == 0 && i + 1 < wargc) {
            out_path = argv[++i];
        } else if (strcmp(a, "--stop-file") == 0 && i + 1 < wargc) {
            stop_file = argv[++i];
        } else if (strcmp(a, "--status-file") == 0 && i + 1 < wargc) {
            status_file = argv[++i];
        } else if (strcmp(a, "--log-file") == 0 && i + 1 < wargc) {
            log_file = argv[++i];
        } else if (strcmp(a, "--tag") == 0 && i + 1 < wargc) {
            tag = argv[++i];
        } else if (strcmp(a, "--hotkey-file") == 0 && i + 1 < wargc) {
            hotkey_file = argv[++i];
        } else if (strcmp(a, "--fg-flag-file") == 0 && i + 1 < wargc) {
            fg_flag_file = argv[++i];
        } else if (strcmp(a, "--esc-flag-file") == 0 && i + 1 < wargc) {
            esc_flag_file = argv[++i];
        } else if (strcmp(a, "-c") == 0 && i + 1 < wargc) {
            max_packets = strtoull(argv[++i], NULL, 10);
        } else if (strcmp(a, "-a") == 0 && i + 1 < wargc) {
            const char *spec = argv[++i];
            if (_strnicmp(spec, "duration:", 9) == 0) {
                double sec = atof(spec + 9);
                if (sec > 0) duration_ms = (uint64_t)(sec * 1000.0);
            }
        } else {
            fprintf(stderr, "ak-cap: unknown argument: %s\n", a);
            rc = 2;
            goto cleanup;
        }
    }

    cap_runtime_t rt = {0};
    rt.status_w = status_file ? utf8_to_wide(status_file) : NULL;
    rt.log_w = log_file ? utf8_to_wide(log_file) : NULL;
    rt.tag_u8 = tag;
    rt.pcap_u8 = out_path;

    bool has_etw = is_etw_ndiscap_present();
    bool want_npcap_only = (_stricmp(backend, "npcap") == 0);
    bool want_etw = (_stricmp(backend, "etw") == 0) || (!want_npcap_only && iface && _strnicmp(iface, "etw:", 4) == 0);
    if (want_npcap_only && iface && _strnicmp(iface, "etw:", 4) == 0) {
        fprintf(stderr, "ak-cap: --backend npcap cannot be combined with ETW interface '%s'\n", iface);
        rt_write_status(&rt, "error", "参数冲突：Npcap 模式不支持 etw: 接口标识");
        rc = 2;
        goto cleanup_rt;
    }

    char load_err[256] = {0};
    bool has_npcap = false;
    if (!want_etw || version_mode || list_mode) {
        has_npcap = load_wpcap(&g_pcap, load_err, sizeof(load_err));
    }

    if (version_mode) {
        printf("ak-cap " AK_CAP_VERSION " (npcap=%s, etw=%s)\n",
               has_npcap ? "ready" : "missing",
               has_etw ? "ready" : "missing");
        fflush(stdout);
        goto cleanup_rt;
    }

    if (list_mode) {
        if (!has_npcap) {
            fprintf(stderr, "ak-cap: %s\n", load_err);
            rc = 2;
            goto cleanup_rt;
        }
        rc = cmd_list_interfaces(&g_pcap);
        goto cleanup_rt;
    }

    if (!out_path) {
        print_usage();
        rc = 2;
        goto cleanup_rt;
    }

    if (want_etw) {
        rc = run_etw_capture(iface ? iface : "etw:all", ports_spec, filter, out_path, stop_file,
                             hotkey_file, fg_flag_file, esc_flag_file, &rt, max_packets, duration_ms, quiet, "explicit",
                             loopback_mode, proxy_proc, proxy_pid);
        goto cleanup_rt;
    }

    if (!has_npcap) {
        if (!want_npcap_only && has_etw) {
            rc = run_etw_capture("etw:all", ports_spec, filter, out_path, stop_file,
                                 hotkey_file, fg_flag_file, esc_flag_file, &rt, max_packets, duration_ms, quiet, "npcap_missing",
                                 loopback_mode, proxy_proc, proxy_pid);
            goto cleanup_rt;
        }
        fprintf(stderr, "ak-cap: %s\n", load_err);
        rt_write_log(&rt, "failed: %s", load_err);
        rt_write_status(&rt, "error", load_err);
        rc = 2;
        goto cleanup_rt;
    }

    if (!iface) {
        print_usage();
        rc = 2;
        goto cleanup_rt;
    }

    rc = run_npcap_capture(&g_pcap, iface, ports_spec, filter, out_path, stop_file, hotkey_file,
                           fg_flag_file, esc_flag_file, &rt, max_packets, duration_ms, quiet, !want_npcap_only,
                           loopback_mode, proxy_proc, proxy_pid);

cleanup_rt:
    free(rt.status_w);
    free(rt.log_w);
cleanup:
    if (InterlockedExchange(&g_active_handle_lock_ready, 0) == 2) {
        DeleteCriticalSection(&g_active_handle_lock);
    }
    if (g_pcap.dll) FreeLibrary(g_pcap.dll);
    for (int i = 0; i < wargc; i++) free(argv[i]);
    free(argv);
    return rc;
}
