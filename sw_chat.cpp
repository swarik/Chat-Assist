#include <iostream>
#include <unordered_set>
#include <iomanip>
#include <sys/ioctl.h>
#include <unistd.h>
#include <fstream>
#include <cstdio>
#include <cctype>
#include <wchar.h>
#include <unordered_map>
#include <sys/stat.h>
#include <dirent.h>
#include <fcntl.h>
#include <poll.h>
#include <cerrno>
#include <sys/types.h>
#include <algorithm>
#include <string>
#include <regex>
#include <vector>
#include <signal.h>
#include <sys/wait.h>
#include <sstream>
#include <locale>
#include <termios.h>
#include <atomic>
#include <thread>
#include <chrono>
#include <ctime>
#include <mutex>
#include <memory>
#include <iterator>
#include <cstring>
#include <cstdlib>
#include <clocale>
#include <readline/readline.h>
#include <readline/history.h>
#include <curl/curl.h>
#include "nlohmann/json.hpp"

using json = nlohmann::json;
// ─────────────────────────── Версия ───────────────────────────
#define APP_VERSION "1.4.98"


// Emoji_Presentation: всегда отображается как emoji (ширина 2)
struct CpRange { uint32_t lo, hi; };
static bool cp_in_ranges(int cp, const CpRange* r, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (cp < static_cast<int>(r[i].lo)) return false;
        if (cp <= static_cast<int>(r[i].hi)) return true;
    }
    return false;
}
static const CpRange EMOJI_PRES[] = {
    {0x231A, 0x231B}, {0x23E9, 0x23EC}, {0x23F0, 0x23F0}, {0x23F3, 0x23F3},
    {0x25FD, 0x25FE}, {0x2614, 0x2615}, {0x2648, 0x2653}, {0x267F, 0x267F},
    {0x2693, 0x2693}, {0x26A1, 0x26A1}, {0x26AA, 0x26AB}, {0x26BD, 0x26BE},
    {0x26C4, 0x26C5}, {0x26CE, 0x26CE}, {0x26D4, 0x26D4}, {0x26EA, 0x26EA},
    {0x26F2, 0x26F3}, {0x26F5, 0x26F5}, {0x26FA, 0x26FA}, {0x26FD, 0x26FD},
    {0x2705, 0x2705}, {0x270A, 0x270B}, {0x2728, 0x2728}, {0x274C, 0x274C},
    {0x274E, 0x274E}, {0x2753, 0x2755}, {0x2757, 0x2757}, {0x2795, 0x2797},
    {0x27B0, 0x27B0}, {0x27BF, 0x27BF}, {0x2B1B, 0x2B1C}, {0x2B50, 0x2B50},
    {0x2B55, 0x2B55}, {0x1F004, 0x1F004}, {0x1F0CF, 0x1F0CF}, {0x1F18E, 0x1F18E},
    {0x1F191, 0x1F19A}, {0x1F1E6, 0x1F1FF}, {0x1F201, 0x1F201}, {0x1F21A, 0x1F21A},
    {0x1F22F, 0x1F22F}, {0x1F232, 0x1F236}, {0x1F238, 0x1F23A}, {0x1F250, 0x1F251},
    {0x1F300, 0x1F320}, {0x1F32D, 0x1F335}, {0x1F337, 0x1F37C}, {0x1F37E, 0x1F393},
    {0x1F3A0, 0x1F3CA}, {0x1F3CF, 0x1F3D3}, {0x1F3E0, 0x1F3F0}, {0x1F3F4, 0x1F3F4},
    {0x1F3F8, 0x1F43E}, {0x1F440, 0x1F440}, {0x1F442, 0x1F4FC}, {0x1F4FF, 0x1F53D},
    {0x1F54B, 0x1F54E}, {0x1F550, 0x1F567}, {0x1F57A, 0x1F57A}, {0x1F595, 0x1F596},
    {0x1F5A4, 0x1F5A4}, {0x1F5FB, 0x1F64F}, {0x1F680, 0x1F6C5}, {0x1F6CC, 0x1F6CC},
    {0x1F6D0, 0x1F6D2}, {0x1F6D5, 0x1F6D7}, {0x1F6DD, 0x1F6DF}, {0x1F6EB, 0x1F6EC},
    {0x1F6F4, 0x1F6FC}, {0x1F7E0, 0x1F7EB}, {0x1F7F0, 0x1F7F0}, {0x1F90C, 0x1F93A},
    {0x1F93C, 0x1F945}, {0x1F947, 0x1F9FF}, {0x1FA70, 0x1FA74}, {0x1FA78, 0x1FA7C},
    {0x1FA80, 0x1FA86}, {0x1FA90, 0x1FAAC}, {0x1FAB0, 0x1FABA}, {0x1FAC0, 0x1FAC5},
    {0x1FAD0, 0x1FAD9}, {0x1FAE0, 0x1FAE7}, {0x1FAF0, 0x1FAF6},
};
static const CpRange EMOJI_CODE[] = {
    {0x0023, 0x0023}, {0x002A, 0x002A}, {0x0030, 0x0039}, {0x00A9, 0x00A9},
    {0x00AE, 0x00AE}, {0x203C, 0x203C}, {0x2049, 0x2049}, {0x2122, 0x2122},
    {0x2139, 0x2139}, {0x2194, 0x2199}, {0x21A9, 0x21AA}, {0x231A, 0x231B},
    {0x2328, 0x2328}, {0x23CF, 0x23CF}, {0x23E9, 0x23F3}, {0x23F8, 0x23FA},
    {0x24C2, 0x24C2}, {0x25AA, 0x25AB}, {0x25B6, 0x25B6}, {0x25C0, 0x25C0},
    {0x25FB, 0x25FE}, {0x2600, 0x2604}, {0x260E, 0x260E}, {0x2611, 0x2611},
    {0x2614, 0x2615}, {0x2618, 0x2618}, {0x261D, 0x261D}, {0x2620, 0x2620},
    {0x2622, 0x2623}, {0x2626, 0x2626}, {0x262A, 0x262A}, {0x262E, 0x262F},
    {0x2638, 0x263A}, {0x2640, 0x2640}, {0x2642, 0x2642}, {0x2648, 0x2653},
    {0x265F, 0x2660}, {0x2663, 0x2663}, {0x2665, 0x2666}, {0x2668, 0x2668},
    {0x267B, 0x267B}, {0x267E, 0x267F}, {0x2692, 0x2697}, {0x2699, 0x2699},
    {0x269B, 0x269C}, {0x26A0, 0x26A1}, {0x26A7, 0x26A7}, {0x26AA, 0x26AB},
    {0x26B0, 0x26B1}, {0x26BD, 0x26BE}, {0x26C4, 0x26C5}, {0x26C8, 0x26C8},
    {0x26CE, 0x26CF}, {0x26D1, 0x26D1}, {0x26D3, 0x26D4}, {0x26E9, 0x26EA},
    {0x26F0, 0x26F5}, {0x26F7, 0x26FA}, {0x26FD, 0x26FD}, {0x2702, 0x2702},
    {0x2705, 0x2705}, {0x2708, 0x270D}, {0x270F, 0x270F}, {0x2712, 0x2712},
    {0x2714, 0x2714}, {0x2716, 0x2716}, {0x271D, 0x271D}, {0x2721, 0x2721},
    {0x2728, 0x2728}, {0x2733, 0x2734}, {0x2744, 0x2744}, {0x2747, 0x2747},
    {0x274C, 0x274C}, {0x274E, 0x274E}, {0x2753, 0x2755}, {0x2757, 0x2757},
    {0x2763, 0x2764}, {0x2795, 0x2797}, {0x27A1, 0x27A1}, {0x27B0, 0x27B0},
    {0x27BF, 0x27BF}, {0x2934, 0x2935}, {0x2B05, 0x2B07}, {0x2B1B, 0x2B1C},
    {0x2B50, 0x2B50}, {0x2B55, 0x2B55}, {0x3030, 0x3030}, {0x303D, 0x303D},
    {0x3297, 0x3297}, {0x3299, 0x3299}, {0x1F004, 0x1F004}, {0x1F0CF, 0x1F0CF},
    {0x1F170, 0x1F171}, {0x1F17E, 0x1F17F}, {0x1F18E, 0x1F18E}, {0x1F191, 0x1F19A},
    {0x1F1E6, 0x1F1FF}, {0x1F201, 0x1F202}, {0x1F21A, 0x1F21A}, {0x1F22F, 0x1F22F},
    {0x1F232, 0x1F23A}, {0x1F250, 0x1F251}, {0x1F300, 0x1F321}, {0x1F324, 0x1F393},
    {0x1F396, 0x1F397}, {0x1F399, 0x1F39B}, {0x1F39E, 0x1F3F0}, {0x1F3F3, 0x1F3F5},
    {0x1F3F7, 0x1F4FD}, {0x1F4FF, 0x1F53D}, {0x1F549, 0x1F54E}, {0x1F550, 0x1F567},
    {0x1F56F, 0x1F570}, {0x1F573, 0x1F57A}, {0x1F587, 0x1F587}, {0x1F58A, 0x1F58D},
    {0x1F590, 0x1F590}, {0x1F595, 0x1F596}, {0x1F5A4, 0x1F5A5}, {0x1F5A8, 0x1F5A8},
    {0x1F5B1, 0x1F5B2}, {0x1F5BC, 0x1F5BC}, {0x1F5C2, 0x1F5C4}, {0x1F5D1, 0x1F5D3},
    {0x1F5DC, 0x1F5DE}, {0x1F5E1, 0x1F5E1}, {0x1F5E3, 0x1F5E3}, {0x1F5E8, 0x1F5E8},
    {0x1F5EF, 0x1F5EF}, {0x1F5F3, 0x1F5F3}, {0x1F5FA, 0x1F64F}, {0x1F680, 0x1F6C5},
    {0x1F6CB, 0x1F6D2}, {0x1F6D5, 0x1F6D7}, {0x1F6DD, 0x1F6E5}, {0x1F6E9, 0x1F6E9},
    {0x1F6EB, 0x1F6EC}, {0x1F6F0, 0x1F6F0}, {0x1F6F3, 0x1F6FC}, {0x1F7E0, 0x1F7EB},
    {0x1F7F0, 0x1F7F0}, {0x1F90C, 0x1F93A}, {0x1F93C, 0x1F945}, {0x1F947, 0x1F9FF},
    {0x1FA70, 0x1FA74}, {0x1FA78, 0x1FA7C}, {0x1FA80, 0x1FA86}, {0x1FA90, 0x1FAAC},
    {0x1FAB0, 0x1FABA}, {0x1FAC0, 0x1FAC5}, {0x1FAD0, 0x1FAD9}, {0x1FAE0, 0x1FAE7},
    {0x1FAF0, 0x1FAF6},
};
static bool is_emoji_presentation(int cp) { return cp_in_ranges(cp, EMOJI_PRES, sizeof(EMOJI_PRES)/sizeof(EMOJI_PRES[0])); }
static bool is_emoji_codepoint(int cp) { return cp_in_ranges(cp, EMOJI_CODE, sizeof(EMOJI_CODE)/sizeof(EMOJI_CODE[0])); }

[[maybe_unused]] static int get_char_width(wchar_t wc) {
    int cp = static_cast<int>(wc);
    if (is_emoji_presentation(cp)) return 2;
    if (is_emoji_codepoint(cp)) return 1; // без VS16 — текстовый
    int w = wcwidth(wc);
    return (w > 0) ? w : 0;
}

// ─────────────────────────── Цвета ───────────────────────────
#define C_RESET   "\033[0m"
#define C_GREEN   "\033[32m"
#define C_INPUT   "\033[96m"   // цвет текста, вводимого пользователем
#define C_CYAN    "\033[36m"
#define C_YELLOW  "\033[33m"
#define C_RED     "\033[31m"
#define C_BLUE    "\033[34m"
#define C_BOLD    "\033[1m"
#define C_GRAY    "\033[90m"
#define C_MAGENTA "\033[35m"
#define C_ITALIC  "\033[3m"
#define C_BG_GRAY "\033[48;5;236m"
#define C_WHITE   "\033[97m"
#define C_CODE_FG "\033[93m"
#define C_QUOTE   "\033[36;3m"
#define C_BULLET  "\033[33m"
#define C_H1      "\033[1;35m"
#define C_H2      "\033[1;36m"
#define C_H3      "\033[1;33m"

// ─────────────────────────── Вспомогательная функция ─────────
// Заменяет emoji-флаги (пары Regional Indicator) на текстовый код [XX]
static std::string replace_flags(const std::string &s) {
    mbtowc(nullptr, nullptr, 0); // Сброс сдвига UTF-8
    std::string result;
    result.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        wchar_t wc = 0;
        int clen = mbtowc(&wc, s.c_str() + i, MB_CUR_MAX);
        if (clen <= 0) { result += s[i++]; continue; }
        int cp = static_cast<int>(wc);
        if (cp >= 0x1F1E0 && cp <= 0x1F1FF) {
            // Первая буква флага
            char letter1 = static_cast<char>('A' + (cp - 0x1F1E6));
            i += clen;
            if (i < s.size()) {
                wchar_t next_cp = 0;
                int next_clen = mbtowc(&next_cp, s.c_str() + i, MB_CUR_MAX);
                if (next_clen > 0 && next_cp >= 0x1F1E0 && next_cp <= 0x1F1FF) {
                    char letter2 = static_cast<char>('A' + (next_cp - 0x1F1E6));
                    result += '[';
                    result += letter1;
                    result += letter2;
                    result += ']';
                    i += next_clen;
                    continue;
                }
            }
            result += '[';
            result += letter1;
            result += ']';
            continue;
        }
        result.append(s, i, clen);
        i += clen;
    }
    return result;
}

static std::string get_home_dir() {
    // Кеш: getenv возвращает pointer в environ, значение не меняется за время
    // работы процесса — читаем один раз.
    static const std::string cached = []() -> std::string {
        const char* h = getenv("HOME");
        return h ? std::string(h) : std::string("/tmp");
    }();
    return cached;
}

// ─────────────────────────── Константы ───────────────────────
#define CMD_TIMEOUT         400
#define MAX_CMD_OUTPUT      50000
#define MAX_FILE_BYTES      200000
#define MAX_IMG_BYTES       1500000
#define IMG_MAXSIDE         1568
#define MAX_MSG_CHARS       120000
#define HISTORY_SAVE_EVERY  8
#define MODELS_PAGE_SIZE    25
#define MODELS_MAX_CACHE    2000
#define RL_HIST_MAX_CHARS   2000
#define MAX_BASH_CHAIN      24

// ─────────────── Субагенты ───────────────
// Фича включена по умолчанию. Выключить: /subagent off или SUBAGENT_ALLOW=0 в конфиге.
#define SUBAGENT_MAX_DEPTH      2   // 1=субагент, 2=суб-субагент; 0=запретить
#define SUBAGENT_MAX_RUNNING    3
#define SUBAGENT_LOG_MAX_BYTES  2000000
static bool g_subagent_enabled = true;
static std::string SUBAGENTS_ROOT;
static const char* SUBAGENT_PREFIX = "You are a subagent spawned by another session. ";

static std::string subagent_prompt_suffix(int max_depth = SUBAGENT_MAX_DEPTH, int max_running = SUBAGENT_MAX_RUNNING, int max_steps = 24) {
    std::string f(3, static_cast<char>(96));
    return std::string("\n\n## СУБАГЕНТЫ (фоновые агенты)\n")
        + "Запуск фонового агента — отдельным блоком:\n"
        + f + "subagent\n"
        + "{\"agent\":\"general\",\"description\":\"3-5 слов\",\"prompt\":\"вся задача и весь нужный контекст\"}\n"
        + f + "\n"
        + "Он работает в своём контексте; ответ придёт отдельным сообщением. Не жди, не опрашивай и не дублируй его работу: займись непересекающимся или коротко скажи, что запустил, и закончи ход. "
        + "Продолжение — тот же блок с \"session_id\". Глубина вложенности — до " + std::to_string(max_depth)
        + ", одновременно — до " + std::to_string(max_running)
        + " субагентов, шагов на задачу — до " + std::to_string(max_steps) + ".\n";
}
static std::string g_subagent_self_id;        // "root:<session>" у корня, id у ребёнка
static std::string g_subagent_self_depth_id;  // то же значение для проверки глубины
static bool g_subagent_headless = false;      // true внутри --subagent

#define MAX_MESSAGES        2000
#define DEFAULT_TEMPERATURE 0.7
#define DEFAULT_MAX_TOKENS  4096
#define DEFAULT_API_BASE    "https://api.302.ai"

// Networking / API / runtime constants (named magic numbers)
#define CURL_TOTAL_TIMEOUT_S      420L
#define CURL_CONNECT_TIMEOUT_S    15L
// Сервер может ответить 100 Continue и замолчать: общий таймаут 420 с
// означал бы «висит, пока не нажмут Ctrl+C». Рвём по тишине.
#define CURL_STALL_TIMEOUT_S      90L
// Шаг 4: явная тишина. first-byte — сколько ждём первый байт ответа,
// idle — сколько ждём следующий кусок после того, как ответ начался.
// LOW_SPEED ловит только «медленнее 1 байт/с»; сервер, отдающий 2 байта
// в секунду, не ловится ничем. Эти два лимита — про тишину, не про скорость.
#ifndef CURL_FIRST_BYTE_TIMEOUT_S
#define CURL_FIRST_BYTE_TIMEOUT_S 90L
#endif
#ifndef CURL_IDLE_TIMEOUT_S
#define CURL_IDLE_TIMEOUT_S       60L
#endif
#define API_MAX_RETRIES           3
#define API_RETRY_BACKOFF_S       2
#define API_MAX_RETRY_AFTER_S     60
#define POLL_SLICE_MS             200
#define HISTORY_NOTIFY_EVERY      24
#define CMD_OUTPUT_HARD_CAP_MULT  4
#define MIN_API_KEY_LEN           10

static std::string HISTORY_FILE;
static std::string SYSTEM_PROMPT_FILE;
static std::string READLINE_HIST_FILE;
static std::string CONFIG_DIR;
static std::string CONFIG_FILE;
static std::string SESSIONS_DIR;
static std::string INFLIGHT_FILE;   // журнал незавершённого запроса

// ─────────────────────────── Глобальное состояние ────────────
static std::vector<std::string> default_stop_sequences();

struct ChatSession {
    std::vector<json> messages;
    std::string       history_file;
    // ****************   модель по умолчанию ******************
    //
    //std::string       model          = "nvidia/nemotron-3-super-120b-a12b:free";
    //std::string       model          = "minimax/minimax-m2.7";
    //std::string       model          = "anthropic/claude-sonnet-4";
    //std::string       model          = "openai/gpt-5.4";
    //std::string       model          = "google/gemini-3.1-pro-preview";
    //std::string       model          = "x-ai/grok-4.20-beta";
    //std::string       model          = "qwen/qwen3.5-397b-a17b";
    //std::string       model          = "qwen/qwen3.6-plus:free";
    //std::string       model          = "xiaomi/mimo-v2-flash";
    //std::string       model          = "xiaomi/mimo-v2-pro"
    std::string       model          = "deepseek-chat";
    //std::string       model          = "anthropic/claude-opus-4.8";
    //std::string       model          = "~google/gemini-pro-latest";
    //std::string       model          = "~anthropic/claude-sonnet-latest";
    //std::string       model          = "qwen-max";
    //std::string       model          = "anthropic/claude-sonnet-4.6";

    std::string       sys_prompt;
    double            temperature    = DEFAULT_TEMPERATURE;
    int               max_tokens     = DEFAULT_MAX_TOKENS;
    int               total_prompt_tokens     = 0;
    int               total_completion_tokens = 0;
    bool              autorun                 = false;
    bool              history_enabled          = false;
    bool              nores                    = false; // выкл по умолчанию
    bool              compact_mode             = false;
    bool              fire                     = false; // FIRE = silent_bash + autorun
    int               fire_level               = 3;     // 0..5, см. /FIRE N
    bool              time_prefix              = false; // префикс даты-времени МСК в начале запроса
    bool              voice_in                 = false; // STT: termux-speech-to-text
    bool              voice_out                = false; // TTS: termux-tts-speak
    std::string       voice_lang;                       // -l (пусто = системный)
    std::string       voice_region;                     // -n
    std::string       voice_variant;                    // -v
    std::string       voice_engine;                     // -e (пусто = default)
    std::string       voice_stream            = "NOTIFICATION"; // -s
    double            voice_pitch             = 1.0;    // -p
    double            voice_rate              = 1.0;    // -r
    bool              voice_short             = false;  // озвучивать только первый абзац
    std::string       session_name             = "default";
    std::string       api_base                 = DEFAULT_API_BASE;
    bool              view_sc                  = false; // /view_sc on: полный текст self-check; off: только [SC]
    bool              think                    = false; // /think on: показывать блоки think; off: скрывать
    bool              debug_raw                = false; // /debug on: писать сырой JSON ответа API
    int               sub_max_depth            = SUBAGENT_MAX_DEPTH; // лимиты субагентов (18.12)
    int               sub_max_running          = SUBAGENT_MAX_RUNNING;
    int               sub_max_steps            = 24;
    int               sub_keep_days            = 7;   // чистить завершённые старше N дней
    int               max_bash_chain           = 48;  // предел шагов bash-цепочки (20.12: было 24)
    std::string       reasoning_effort         = ""; // пусто=auto; low|medium|high|xhigh|max
    std::vector<std::string> stop_sequences = default_stop_sequences(); // 23.12: стоп-последовательности против мусора в генерации
    std::unordered_map<std::string, std::string> aliases;
};

static ChatSession G;

// ── Предобъявления субагентов (определения ниже, перед main) ──
static std::string subagent_spawn(const std::string& agent,
                                  const std::string& description,
                                  const std::string& prompt,
                                  const std::string& model,
                                  const std::string& session_id,
                                  const std::string& parent_id,
                                  const std::string& parent_depth_id,
                                  std::string& err);
static std::string subagent_handle_blocks(const std::string& answer);
static std::string subagent_collect_reports(const std::string& parent_id);
static int subagent_headless(const std::string& dir);

// ───────── /undo снапшоты ─────────
static std::vector<std::vector<json>> g_undo_stack;
// На 235 МБ RAM каждый снимок — это полная копия G.messages (~json,
// на длинной сессии может быть единицы МБ). 8 отмен достаточно, 20 — риск OOM.
static const size_t UNDO_MAX = 8;
static void push_undo_snapshot() {
    g_undo_stack.push_back(G.messages);
    if (g_undo_stack.size() > UNDO_MAX)
        g_undo_stack.erase(g_undo_stack.begin());
}

// Fallback-список, если API/кэш недоступны
static const std::vector<std::string> DEFAULT_MODELS = {
    "claude-sonnet-5",
    "claude-fable-5",
    "gpt-5.6-terra",
    "gpt-5.6-sol",
    "gemini-3.1-pro-preview",
    "grok-4.5",
    "deepseek-reasoner",
    "deepseek-chat",
    "qwen3.7-max",
    "qwen3.7-plus",
    "MiniMax-M3",
    "glm-5.2",
    "kimi-k2.7-code",
    "doubao-seed-2-1-turbo-260628",
    "doubao-seed-2-1-pro-260628"
};
// Живой список (кэш/API); при старте = DEFAULT_MODELS
static std::vector<std::string> AVAILABLE_MODELS = DEFAULT_MODELS;
// Последний показанный (отфильтрованный) список — /model N берёт номера отсюда
static std::vector<std::string> LAST_MODEL_VIEW;
static std::string MODELS_CACHE_FILE;
// live pricing from /v1/models when API provides it: model -> (prompt$/MTok, completion$/MTok)
static std::unordered_map<std::string, std::pair<double,double>> MODEL_PRICING_LIVE;

// ─────────────────────────── Сигналы ─────────────────────────
// g_exit_requested: 1 = выход из программы
// g_stream_abort:   1 = прервать текущий стриминг (Ctrl+C во время ответа)
static volatile sig_atomic_t g_exit_requested = 0;
static volatile sig_atomic_t g_stream_abort   = 0;
static volatile sig_atomic_t g_in_streaming   = 0; // 1 пока идёт стриминг API
static volatile sig_atomic_t g_in_bash        = 0; // 1 пока выполняется bash-блок
static volatile sig_atomic_t g_last_sig_time  = 0; // время последнего Ctrl+C
static bool g_dry_run = false;                     // --dry-run: не выполнять bash-блоки
static std::mutex g_stream_mutex;

// Логика Ctrl+C:
//  * во время операции (curl/bash/пауза) первый Ctrl+C прерывает её;
//  * повторный Ctrl+C в течение 2 сек — выход из программы;
//  * вне операции — выход из программы.
// Только async-signal-safe действия (time(), запись sig_atomic_t).
static void signal_handler(int /*sig*/) {
    time_t now = time(nullptr);
    bool double_press = (g_last_sig_time != 0 &&
                         static_cast<long>((now - static_cast<time_t>(g_last_sig_time))) <= 2);
    g_last_sig_time = static_cast<sig_atomic_t>(now);
    if (g_in_streaming || g_in_bash) {
        g_stream_abort = 1;                      // прервать текущую операцию
        if (double_press) g_exit_requested = 1;  // ...и выйти из программы
    } else {
        g_exit_requested = 1;
    }
}

// ─────────────────────────── API ключ ────────────────────────
static std::string get_api_key() {
    const char* env = getenv("302_API_KEY");
    if (env && std::string(env).size() > 10) return std::string(env);
    std::string home = get_home_dir();
    std::string keyfile = home + "/.config/302_key";

    // P0.3: предупреждаем, если файл ключа доступен группе/остальным, и пробуем
    // исправить права автоматически (chmod 600).
    {
        struct stat st;
        if (stat(keyfile.c_str(), &st) == 0) {
            if ((st.st_mode & (S_IRWXG | S_IRWXO)) != 0) {
                std::cerr << C_YELLOW
                          << "[WARN: " << keyfile << " доступен группе/остальным (mode "
                          << std::oct << (st.st_mode & 0777) << std::dec
                          << "). Исправляю на 600...]"
                          << C_RESET << std::endl;
                chmod(keyfile.c_str(), 0600);
            }
        }
    }

    std::ifstream f(keyfile);
    if (f.is_open()) {
        std::string key;
        std::getline(f, key);
        while (!key.empty() && (key.back() == '\n' || key.back() == '\r' || key.back() == ' '))
            key.pop_back();
        if (key.size() > 10) return key;
    }
    std::cerr << C_RED << "[ОШИБКА: API ключ не найден!]" << C_RESET << std::endl;
    return "";
}

// ─────────────────────────── UTF-8 ───────────────────────────
std::string sanitize_utf8(const std::string &input) {
    std::string result;
    result.reserve(input.size());
    size_t i = 0;
    while (i < input.size()) {
        unsigned char c = input[i];
        int len = 0;
        if      (c <= 0x7F)               len = 1;
        else if ((c & 0xE0) == 0xC0)      len = 2;
        else if ((c & 0xF0) == 0xE0)      len = 3;
        else if ((c & 0xF8) == 0xF0)      len = 4;
        else { ++i; continue; }
        if (i + static_cast<size_t>(len) > input.size()) break;
        bool valid = true;
        for (int j = 1; j < len; ++j)
            if ((input[i+j] & 0xC0) != 0x80) { valid = false; break; }
        if (valid) { result.append(input, i, len); i += len; }
        else ++i;
    }
    return result;
}

// ─────────────────────────── Markdown рендер ─────────────────
static std::string render_inline_md(const std::string &line) {
    std::string out;
    out.reserve(line.size() * 2);
    size_t i = 0, len = line.size();
    while (i < len) {
        // Инлайн-код
        if (line[i] == '`' && (i+1 < len) && line[i+1] != '`') {
            size_t end = line.find('`', i+1);
            if (end != std::string::npos) {
                out += C_BG_GRAY; out += C_CODE_FG;
                out += line.substr(i+1, end-i-1);
                out += C_RESET;
                i = end + 1; continue;
            }
        }
        // **bold**
        if (i+1 < len && line[i] == '*' && line[i+1] == '*') {
            size_t end = line.find("**", i+2);
            if (end != std::string::npos) {
                out += C_BOLD;
                out += line.substr(i+2, end-i-2);
                out += C_RESET;
                i = end + 2; continue;
            }
        }
        // __bold__
        if (i+1 < len && line[i] == '_' && line[i+1] == '_') {
            size_t end = line.find("__", i+2);
            if (end != std::string::npos) {
                out += C_BOLD;
                out += line.substr(i+2, end-i-2);
                out += C_RESET;
                i = end + 2; continue;
            }
        }
        // *italic* — skip if space after opening or before closing *
        if (line[i] == '*' && i+1 < len && line[i+1] != '*' && line[i+1] != ' ') {
            size_t end = line.find('*', i+1);
            if (end != std::string::npos && end > i+1 && line[end-1] != ' '
                && (end+1 >= len || line[end+1] != '*')) {
                out += C_ITALIC;
                out += line.substr(i+1, end-i-1);
                out += C_RESET;
                i = end + 1; continue;
            }
        }
        out += line[i]; ++i;
    }
    return out;
}

// ─────────────────────────── Markdown таблицы ─────────────────
static std::vector<std::string> split_table_cells(const std::string &line) {
    std::vector<std::string> cells;
    std::string trimmed = line;
    while (!trimmed.empty() && trimmed.front() == '|') trimmed.erase(0, 1);
    while (!trimmed.empty() && trimmed.back() == '|') trimmed.pop_back();
    std::istringstream ss(trimmed);
    std::string cell;
    while (std::getline(ss, cell, '|')) {
        size_t start = cell.find_first_not_of(' ');
        size_t end = cell.find_last_not_of(' ');
        if (start != std::string::npos)
            cells.push_back(cell.substr(start, end - start + 1));
        else
            cells.push_back("");
    }
    return cells;
}

// Визуальная ширина UTF-8 строки (без ANSI escape)
// Визуальная ширина UTF-8 строки (без ANSI escape)
// Фильтрует zero-width и combining символы (U+FE0F, U+200D и т.д.)
// Визуальная ширина UTF-8 строки (без ANSI escape)
// Проверка: является ли codepoint emoji (требует VS для отображения как emoji)
static size_t visible_width(const std::string &s) {
    mbtowc(nullptr, nullptr, 0); // Сброс сдвига UTF-8
    // 1. Убираем ANSI escape-последовательности (CSI и простые)
    std::string stripped;
    stripped.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        if (s[i] == '\033') {
            ++i;
            if (i < s.size() && s[i] == '[') {
                ++i;
                while (i < s.size() && !((s[i] >= '@' && s[i] <= '~'))) ++i;
                if (i < s.size()) ++i;
            } else if (i < s.size()) {
                ++i;
            }
            continue;
        }
        stripped += s[i++];
    }
    
    // 2. Декодируем UTF-8, считаем ширину с учётом emoji и variation selectors
    size_t w = 0;
    i = 0;
    while (i < stripped.size()) {
        wchar_t wc = 0;
        int clen = mbtowc(&wc, stripped.c_str() + i, MB_CUR_MAX);
        if (clen <= 0) { i++; continue; }

        // Ширина символа = wcwidth(codepoint).
        // Замерено позицией курсора (\e[6n) прямо в Termux — совпадает для ВСЕХ
        // эмодзи и комбинированных последовательностей:
        //   VS16:   ☁️  = wcwidth(U+2601)+wcwidth(U+FE0F) = 1+0 = 1
        //   VS16:   ⛅️  = wcwidth(U+26C5)+wcwidth(U+FE0F) = 2+0 = 2
        //   ZWJ:    👨🇳? = 👨+ZWJ+👩+ZWJ+👧 = 2+0+2+0+2 = 6 (Termux НЕ склеивает)
        //   тон:    👍🏽 = wcwidth(U+1F44D)+wcwidth(U+1F3FD) = 2+2 = 4 (skin tone НЕ zero)
        //   флаг:   🇷🇺 = 1+1 = 2
        //   keycap: 1️⃣ = 1+0+0 = 1
        // Вариационные селекторы/ZWJ/combining имеют wcwidth=0 и сами дают 0.
        // Спец-таблицы EMOJI_PRES/EMOJI_CODE больше НЕ используются.
        int char_w = wcwidth(wc);
        if (char_w > 0) w += static_cast<size_t>(char_w);
        i += clen;
    }
    return w;
}

// ── Терминал / word-wrap ─────────────────────────────────────
static bool is_compact();  // определена ниже
static int get_terminal_width() {
    struct winsize ws;
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0)
        return static_cast<int>(ws.ws_col);
    return 80;
}

// Жадный word-wrap plain-текста по визуальной ширине (UTF-8 aware).
static std::vector<std::string> wrap_plain(const std::string& s, size_t max_w) {
    std::vector<std::string> out;
    if (max_w < 8) max_w = 8;
    std::istringstream ss(s);
    std::string word, cur;
    size_t cur_w = 0;
    while (ss >> word) {
        size_t ww = visible_width(word);
        if (ww > max_w) {
            if (!cur.empty()) { out.push_back(cur); cur.clear(); cur_w = 0; }
            size_t i = 0, cw = 0;
            std::string chunk;
            while (i < word.size()) {
                unsigned char c = static_cast<unsigned char>(word[i]);
                int len = 1;
                if (c >= 0xF0) len = 4;
                else if (c >= 0xE0) len = 3;
                else if (c >= 0xC0) len = 2;
                if (i + static_cast<size_t>(len) > word.size()) len = 1;
                std::string tok = word.substr(i, len);
                int tw = static_cast<int>(visible_width(tok));
                if (cw + static_cast<size_t>(tw) > max_w && !chunk.empty()) {
                    out.push_back(chunk); chunk.clear(); cw = 0;
                }
                chunk += tok; cw += static_cast<size_t>(tw);
                i += static_cast<size_t>(len);
            }
            if (!chunk.empty()) out.push_back(chunk);
            continue;
        }
        size_t sep = cur.empty() ? 0 : 1;
        if (cur_w + sep + ww > max_w && !cur.empty()) {
            out.push_back(cur);
            cur = word; cur_w = ww;
        } else {
            if (!cur.empty()) { cur += ' '; cur_w += 1; }
            cur += word; cur_w += ww;
        }
    }
    if (!cur.empty()) out.push_back(cur);
    if (out.empty()) out.push_back("");
    return out;
}

// Обрезка строки, содержащей ANSI-эскейпы, до видимой ширины.
// ANSI-коды копируются без учёта ширины; обрезка идёт по видимым символам.
// truncated=true, если что-то отрезано (в конце добавлен C_RESET).
static std::string truncate_to_visible_ansi(const std::string& s, size_t max_w, bool& truncated) {
    std::string out;
    out.reserve(s.size());
    size_t w = 0, i = 0;
    bool cut = false;
    while (i < s.size()) {
        if (s[i] == '\033') {
            size_t start = i++;
            if (i < s.size() && s[i] == '[') {
                ++i;
                while (i < s.size() && !(s[i] >= '@' && s[i] <= '~')) ++i;
                if (i < s.size()) ++i;
            } else if (i < s.size()) {
                ++i;
            }
            out.append(s, start, i - start);
            continue;
        }
        unsigned char c = static_cast<unsigned char>(s[i]);
        int len = 1;
        if (c >= 0xF0) len = 4;
        else if (c >= 0xE0) len = 3;
        else if (c >= 0xC0) len = 2;
        if (i + static_cast<size_t>(len) > s.size()) len = 1;
        std::string tok = s.substr(i, static_cast<size_t>(len));
        size_t tw = visible_width(tok);
        if (w + tw > max_w) { cut = true; break; }
        out += tok; w += tw; i += static_cast<size_t>(len);
    }
    if (cut) out += C_RESET;
    truncated = cut;
    return out;
}

static void render_table_row(const std::vector<std::string> &cells, const std::vector<size_t> &col_widths, bool is_header = false) {
    std::cout << C_GRAY << "\xe2\x94\x82" << C_RESET;
    for (size_t i = 0; i < cells.size(); ++i) {
        size_t col_w = (i < col_widths.size()) ? col_widths[i] : 12;
        // Сначала накладываем ANSI-разметку (bold / inline-code), затем обрезаем
        // по видимой ширине — иначе markdown-теги ** и ` искажают расчёт паддинга.
        std::string rendered = render_inline_md(cells[i]);
        std::string shown;
        bool truncated = false;
        if (visible_width(rendered) > col_w) {
            size_t keep = (col_w > 1) ? (col_w - 1) : col_w;
            shown = truncate_to_visible_ansi(rendered, keep, truncated);
            shown += "\xe2\x80\xa6"; // …
            truncated = true;
        } else {
            shown = rendered;
        }
        size_t vis_w = visible_width(shown);
        size_t pad = (vis_w < col_w) ? (col_w - vis_w) : 0;
        std::cout << " ";
        if (is_header) std::cout << C_BOLD;
        std::cout << shown;
        if (is_header || truncated) std::cout << C_RESET;
        std::cout << std::string(pad, ' ') << " ";
        std::cout << C_GRAY << "\xe2\x94\x82" << C_RESET;
    }
    std::cout << "\n";
}

// ── Выравнивание ASCII/box-art внутри code-блоков ─────────────
// Модель рисует рамки, считая эмодзи шириной 2, но Termux рисует
// ☁️/🌡️/🌤️ (codepoint+VS16) шириной 1. Плюс модель сама косячит с
// паддингом. Границы рамки состоят только из box-drawing (ширина 1) —
// их длина = задумка модели. Подгоняем каждую строку рамки под общую
// ширину, добавляя/убирая хвостовые пробелы. Не-рамки не трогаем.
static size_t bxa_seq_len(unsigned char c) {
    if (c < 0x80) return 1;
    if ((c & 0xE0) == 0xC0) return 2;
    if ((c & 0xF0) == 0xE0) return 3;
    if ((c & 0xF8) == 0xF0) return 4;
    return 1;
}
static int bxa_cp_at(const std::string &s, size_t i, size_t &len) {
    unsigned char c = static_cast<unsigned char>(s[i]);
    len = bxa_seq_len(c);
    if (len == 1 || i + len > s.size()) { len = 1; return c; }
    int cp = 0;
    if (len == 2) cp = ((c & 0x1F) << 6) | (s[i+1] & 0x3F);
    else if (len == 3) cp = ((c & 0x0F) << 12) | ((s[i+1] & 0x3F) << 6) | (s[i+2] & 0x3F);
    else cp = ((c & 0x07) << 18) | ((s[i+1] & 0x3F) << 12) | ((s[i+2] & 0x3F) << 6) | (s[i+3] & 0x3F);
    return cp;
}
static bool bxa_is_box(int cp) { return cp >= 0x2500 && cp <= 0x257F; }

static std::vector<std::string> realign_box_art(const std::vector<std::string>& in) {
    // 1. Целевая ширина = максимальная ширина строки из чистых box-drawing.
    size_t target = 0;
    for (auto &l : in) {
        if (l.empty()) continue;
        bool all = true; size_t i = 0;
        while (i < l.size()) { size_t n; int cp = bxa_cp_at(l, i, n);
            if (!bxa_is_box(cp)) { all = false; break; } i += n; }
        if (all) { size_t w = visible_width(l); if (w > target) target = w; }
    }
    // 2. Считаем, сколько строк "в рамке" (начинаются и кончаются box-drawing).
    size_t framed = 0;
    for (auto &l : in) {
        if (l.size() < 2) continue;
        size_t n1; int a = bxa_cp_at(l, 0, n1);
        size_t last = 0, i = 0; while (i < l.size()) { size_t n; bxa_cp_at(l, i, n); last = i; i += n; }
        size_t n2; int b = bxa_cp_at(l, last, n2);
        if (bxa_is_box(a) && bxa_is_box(b)) ++framed;
    }
    bool art = (framed >= 2 && target > 0);
    std::vector<std::string> out;
    for (auto &l : in) {
        if (!art || l.size() < 2) { out.push_back(l); continue; }
        size_t n1; int a = bxa_cp_at(l, 0, n1);
        size_t last = 0, i = 0; while (i < l.size()) { size_t n; bxa_cp_at(l, i, n); last = i; i += n; }
        size_t n2; int b = bxa_cp_at(l, last, n2);
        if (!bxa_is_box(a) || !bxa_is_box(b)) { out.push_back(l); continue; }
        std::string first = l.substr(0, n1), lastc = l.substr(last, n2);
        std::string inner = l.substr(n1, last - n1);
        size_t e = inner.size(); while (e > 0 && inner[e-1] == ' ') --e;
        inner = inner.substr(0, e);
        size_t wf = visible_width(first), wl = visible_width(lastc);
        size_t tw = (target > wf + wl) ? (target - wf - wl) : 0;
        size_t iw = visible_width(inner);
        std::string res = first + inner;
        if (iw < tw) res += std::string(tw - iw, ' ');
        res += lastc;
        out.push_back(res);
    }
    return out;
}

// ── HTML-сущности ─────────────────────────────────────────────
// Модели любят вставлять &nbsp; &amp; &quot; &#8212; и т.п. «для красоты».
// В терминале они печатаются буквально и ломают вид. Раскрываем основные
// сущности в обычном тексте (в code-блоках НЕ трогаем — там это может
// быть настоящий пример HTML-кода).
static std::string unescape_html(const std::string &s) {
    if (s.find('&') == std::string::npos) return s;
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        if (s[i] != '&') { out += s[i++]; continue; }
        size_t semi = s.find(';', i + 1);
        if (semi == std::string::npos || semi - i > 12) { out += s[i++]; continue; }
        std::string ent = s.substr(i + 1, semi - i - 1);
        std::string rep;
        bool matched = true;
        if      (ent == "nbsp")   rep = " ";
        else if (ent == "amp")    rep = "&";
        else if (ent == "lt")     rep = "<";
        else if (ent == "gt")     rep = ">";
        else if (ent == "quot")   rep = "\"";
        else if (ent == "apos")   rep = "'";
        else if (ent == "copy")   rep = "\xc2\xa9";
        else if (ent == "reg")    rep = "\xc2\xae";
        else if (ent == "trade")  rep = "\xe2\x84\xa2";
        else if (ent == "hellip") rep = "\xe2\x80\xa6";
        else if (ent == "mdash")  rep = "\xe2\x80\x94";
        else if (ent == "ndash")  rep = "\xe2\x80\x93";
        else if (ent == "deg")    rep = "\xc2\xb0";
        else if (ent == "times")  rep = "\xc3\x97";
        else if (!ent.empty() && ent[0] == '#') {
            unsigned long cp = 0;
            bool ok = true;
            if (ent.size() > 1 && (ent[1] == 'x' || ent[1] == 'X')) {
                for (size_t k = 2; k < ent.size(); ++k) {
                    char c = ent[k]; int d;
                    if      (c >= '0' && c <= '9') d = c - '0';
                    else if (c >= 'a' && c <= 'f') d = c - 'a' + 10;
                    else if (c >= 'A' && c <= 'F') d = c - 'A' + 10;
                    else { ok = false; break; }
                    cp = cp * 16 + static_cast<unsigned long>(d);
                    if (cp > 0x10FFFF) { ok = false; break; }
                }
            } else {
                for (size_t k = 1; k < ent.size(); ++k) {
                    char c = ent[k];
                    if (c < '0' || c > '9') { ok = false; break; }
                    cp = cp * 10 + static_cast<unsigned long>(c - '0');
                    if (cp > 0x10FFFF) { ok = false; break; }
                }
            }
            if (ok && cp > 0 && cp <= 0x10FFFF &&
                !(cp >= 0xD800 && cp <= 0xDFFF) && cp != 0) {
                if (cp < 0x80) {
                    rep += static_cast<char>(cp);
                } else if (cp < 0x800) {
                    rep += static_cast<char>(0xC0 | (cp >> 6));
                    rep += static_cast<char>(0x80 | (cp & 0x3F));
                } else if (cp < 0x10000) {
                    rep += static_cast<char>(0xE0 | (cp >> 12));
                    rep += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
                    rep += static_cast<char>(0x80 | (cp & 0x3F));
                } else {
                    rep += static_cast<char>(0xF0 | (cp >> 18));
                    rep += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
                    rep += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
                    rep += static_cast<char>(0x80 | (cp & 0x3F));
                }
            } else {
                matched = false;
            }
        }
        else matched = false;
        if (matched) { out += rep; i = semi + 1; }
        else         { out += s[i++]; }
    }
    return out;
}

static void render_markdown(const std::string &text) {
    std::istringstream ss(text);
    std::string line;
    bool in_code = false;
    std::vector<std::string> code_lines;
    while (std::getline(ss, line)) {
        // Прерывание длинного вывода по Ctrl+C.
        if (g_stream_abort) {
            std::cout << "\n" << C_YELLOW << "[вывод прерван]" << C_RESET << std::endl;
            break;
        }
        if (!line.empty() && line.back() == '\r') line.pop_back();

        // Блок кода
        if (line.size() >= 3 && line.substr(0,3) == "```") {
            if (!in_code) {
                in_code = true;
                std::string lang = line.size() > 3 ? line.substr(3) : "code";
                while (!lang.empty() && lang[0]==' ') lang.erase(0,1);
                if (lang.empty()) lang = "code";
                std::cout << C_GRAY << "\xe2\x94\x8c\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80 "
                          << lang << " \xe2\x94\x80\xe2\x94\x80\xe2\x94\x80" << C_RESET << "\n";
            } else {
                in_code = false;
                for (auto &cl : realign_box_art(code_lines))
                    std::cout << C_GRAY << "\xe2\x94\x82 " << C_WHITE << cl << C_RESET << "\n";
                code_lines.clear();
                std::cout << C_GRAY
                          << "\xe2\x94\x94\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80"
                             "\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80"
                             "\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80"
                          << C_RESET << "\n";
            }
            continue;
        }
        if (in_code) {
            code_lines.push_back(line);
            continue;
        }
        // Раскрываем HTML-сущности (&nbsp; &amp; &#8212; и т.п.) в обычном тексте
        line = unescape_html(line);

        // Заголовки
        if (line.size()>=4 && line.substr(0,4)=="### ") {
            std::cout << C_H3 << "  \xe2\x96\xb8 " << line.substr(4) << C_RESET << "\n"; continue;
        }
        if (line.size()>=3 && line.substr(0,3)=="## ") {
            std::cout << C_H2 << " \xe2\x96\xb8 " << line.substr(3) << C_RESET << "\n"; continue;
        }
        if (line.size()>=2 && line.substr(0,2)=="# ") {
            std::cout << C_H1 << "\xe2\x96\xb8 " << line.substr(2) << C_RESET << "\n"; continue;
        }

        // Цитата
        if (!line.empty() && line[0]=='>') {
            std::string c = line.size()>1 ? line.substr(1) : "";
            if (!c.empty() && c[0]==' ') c.erase(0,1);
            if (is_compact()) {
                std::cout << "  \xe2\x94\x83 " << c << "\n";
            } else {
                int tw = get_terminal_width();
                size_t wrap_w = (tw > 12) ? static_cast<size_t>((tw - 4)) : 40;
                auto wrapped = wrap_plain(c, wrap_w);
                for (size_t k = 0; k < wrapped.size(); ++k) {
                    if (k == 0) std::cout << C_QUOTE << "  \xe2\x94\x83 ";
                    else        std::cout << "    ";
                    std::cout << render_inline_md(wrapped[k]) << C_RESET << "\n";
                }
            }
            continue;
        }

        // Горизонтальная линия
        if (line.size()>=3) {
            bool hr = true; char ch = line[0];
            if (ch=='-'||ch=='*'||ch=='_') {
                for (char x:line) if(x!=ch&&x!=' '){hr=false;break;}
            } else hr=false;
            if (hr) {
                std::cout << C_GRAY
                    << "  \xe2\x94\x80\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80"
                       "\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80"
                       "\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80"
                       "\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80"
                       "\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80"
                       "\xe2\x94\x80\xe2\x94\x80"
                    << C_RESET << "\n";
                continue;
            }
        }

        // Маркированный список (- или *)
        if (line.size()>=2 && (line[0]=='-'||line[0]=='*') && line[1]==' ') {
            {
                std::string body = line.substr(2);
                if (is_compact()) {
                    std::cout << "  \xe2\x80\xa2 " << body << "\n";
                } else {
                    int tw = get_terminal_width();
                    size_t wrap_w = (tw > 12) ? static_cast<size_t>((tw - 4)) : 40;
                    auto wrapped = wrap_plain(body, wrap_w);
                    for (size_t k = 0; k < wrapped.size(); ++k) {
                        if (k == 0) std::cout << C_BULLET << "  \xe2\x80\xa2 " << C_RESET;
                        else        std::cout << "    ";
                        std::cout << render_inline_md(wrapped[k]) << "\n";
                    }
                }
            }
            continue;
        }

        // Нумерованный список
        { size_t p=0;
          while(p<line.size()&&line[p]>='0'&&line[p]<='9') ++p;
          if (p>0&&p<line.size()&&line[p]=='.'&&p+1<line.size()&&line[p+1]==' ') {
              {
                  std::string num = line.substr(0, p);
                  std::string body = line.substr(p + 2);
                  std::string prefix = "  " + num + ". ";
                  if (is_compact()) {
                      std::cout << prefix << body << "\n";
                  } else {
                      int tw = get_terminal_width();
                      size_t prefix_w = 2 + num.size() + 2;
                      size_t wrap_w = (tw > static_cast<int>(prefix_w) + 8) ? static_cast<size_t>((tw - prefix_w)) : 40;
                      auto wrapped = wrap_plain(body, wrap_w);
                      for (size_t k = 0; k < wrapped.size(); ++k) {
                          if (k == 0) std::cout << C_BULLET << prefix << C_RESET;
                          else        std::cout << std::string(prefix_w, ' ');
                          std::cout << render_inline_md(wrapped[k]) << "\n";
                      }
                  }
              }
              continue;
          }
        }

        // Вложенный список (2+ пробела)
        if (line.size()>=4) {
            size_t sp=0;
            while(sp<line.size()&&line[sp]==' ') ++sp;
            if (sp>=2 && sp<line.size() && (line[sp]=='-'||line[sp]=='*')
                && sp+1<line.size() && line[sp+1]==' ') {
                std::string ind(sp/2, ' ');
                std::string body = line.substr(sp + 2);
                std::string prefix = "  " + ind + "\xe2\x97\xa6 ";
                if (is_compact()) {
                    std::cout << prefix << body << "\n";
                } else {
                    int tw = get_terminal_width();
                    size_t prefix_w = 2 + ind.size() + 3; // "  " + ind + "◦ "
                    size_t wrap_w = (tw > static_cast<int>(prefix_w) + 8) ? static_cast<size_t>((tw - prefix_w)) : 40;
                    auto wrapped = wrap_plain(body, wrap_w);
                    for (size_t k = 0; k < wrapped.size(); ++k) {
                        if (k == 0) std::cout << C_BULLET << prefix << C_RESET;
                        else        std::cout << std::string(prefix_w, ' ');
                        std::cout << render_inline_md(wrapped[k]) << "\n";
                    }
                }
                continue;
            }
        }

        // ── Markdown таблицы (двухпроходный рендер) ──
        std::vector<size_t> table_col_widths;
        if (line.find('|') != std::string::npos) {
            auto first_cells = split_table_cells(replace_flags(line));
            if (first_cells.size() >= 2) {
                auto check_sep = [](const std::string &l) -> bool {
                    bool has_dash = false;
                    for (char c : l) {
                        if (c == '-') has_dash = true;
                        else if (c != '|' && c != ' ' && c != ':') return false;
                    }
                    return has_dash;
                };
                std::vector<std::vector<std::string>> table_rows;
                std::vector<bool> is_sep_row;
                table_rows.push_back(first_cells);
                is_sep_row.push_back(check_sep(line));
                std::string next_line;
                bool has_leftover = false;
                std::string leftover;
                while (std::getline(ss, next_line)) {
                    if (!next_line.empty() && next_line.back() == '\r') next_line.pop_back();
                    if (next_line.find('|') == std::string::npos) {
                        has_leftover = true; leftover = next_line; break;
                    }
                    auto nc = split_table_cells(replace_flags(next_line));
                    if (nc.size() < 2) { has_leftover = true; leftover = next_line; break; }
                    is_sep_row.push_back(check_sep(next_line));
                    table_rows.push_back(nc);
                }
                size_t max_cols = 0;
                for (auto &row : table_rows) if (row.size() > max_cols) max_cols = row.size();
                table_col_widths.assign(max_cols, 0);
                for (size_t ri = 0; ri < table_rows.size(); ++ri) {
                    if (is_sep_row[ri]) continue;
                    for (size_t ci = 0; ci < table_rows[ri].size(); ++ci) {
                        size_t w = visible_width(render_inline_md(table_rows[ri][ci]));
                        if (w > table_col_widths[ci]) table_col_widths[ci] = w;
                    }
                }
                for (auto &w : table_col_widths) if (w < 3) w = 3;
                // Адаптация к ширине терминала (и в компакт-режиме тоже)
                {
                    int tw = get_terminal_width();
                    if (tw > 20) {
                        // Точная ширина таблицы: 1 + Σ(col_w + 3) = 1 + Σ(col_w) + 3*max_cols
                        auto table_total = [&]() -> size_t {
                            size_t t = 1 + 3 * max_cols;
                            for (auto w : table_col_widths) t += w;
                            return t;
                        };
                        // Минимальная ширина колонки: 3 обычно, 2 — если иначе не влезаем
                        size_t min_col = 3;
                        if (1 + 3 * max_cols + min_col * max_cols > static_cast<size_t>(tw))
                            min_col = 2;
                        // Сжимаем самую широкую колонку, пока таблица не влезет
                        while (table_total() > static_cast<size_t>(tw)) {
                            size_t wi = 0;
                            for (size_t ci = 1; ci < table_col_widths.size(); ++ci)
                                if (table_col_widths[ci] > table_col_widths[wi]) wi = ci;
                            if (table_col_widths[wi] <= min_col) break;
                            --table_col_widths[wi];
                        }
                    }
                }
                std::cout << C_GRAY << "\xe2\x94\x8c";
                for (size_t ci = 0; ci < max_cols; ++ci) {
                    for (size_t k = 0; k < table_col_widths[ci] + 2; ++k) std::cout << "\xe2\x94\x80";
                    std::cout << ((ci + 1 < max_cols) ? "\xe2\x94\xac" : "\xe2\x94\x90");
                }
                std::cout << C_RESET << "\n";
                bool header_done = false;
                for (size_t ri = 0; ri < table_rows.size(); ++ri) {
                    if (is_sep_row[ri]) {
                        std::cout << C_GRAY << "\xe2\x94\x9c";
                        for (size_t ci = 0; ci < max_cols; ++ci) {
                            for (size_t k = 0; k < table_col_widths[ci] + 2; ++k) std::cout << "\xe2\x94\x80";
                            std::cout << ((ci + 1 < max_cols) ? "\xe2\x94\xbc" : "\xe2\x94\xa4");
                        }
                        std::cout << C_RESET << "\n";
                        header_done = true;
                        continue;
                    }
                    render_table_row(table_rows[ri], table_col_widths, !header_done);
                }
                std::cout << C_GRAY << "\xe2\x94\x94";
                for (size_t ci = 0; ci < max_cols; ++ci) {
                    for (size_t k = 0; k < table_col_widths[ci] + 2; ++k) std::cout << "\xe2\x94\x80";
                    std::cout << ((ci + 1 < max_cols) ? "\xe2\x94\xb4" : "\xe2\x94\x98");
                }
                std::cout << C_RESET << "\n";
                if (has_leftover && !leftover.empty()) {
                    std::cout << render_inline_md(leftover) << "\n";
                }
                continue;
            }
        }
        
        if (is_compact()) {
            // В компакт-режиме тоже раскрываем инлайн-разметку (**жирный**, `код`),
            // но БЕЗ переноса строк (compact = без word-wrap).
            std::cout << render_inline_md(line) << C_RESET << "\n";
        } else {
            int tw = get_terminal_width();
            auto wrapped = wrap_plain(line, static_cast<size_t>((tw > 8 ? tw : 80)));
            for (auto &wseg : wrapped)
                std::cout << render_inline_md(wseg) << "\n";
        }
    }
    if (in_code) {
        for (auto &cl : realign_box_art(code_lines))
            std::cout << C_GRAY << "\xe2\x94\x82 " << C_WHITE << cl << C_RESET << "\n";
        code_lines.clear();
        std::cout << C_GRAY
                  << "\xe2\x94\x94\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80"
                     "\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80"
                     "\xe2\x94\x80\xe2\x94\x80\xe2\x94\x80"
                  << C_RESET << "\n";
    }
}

// ─────────────────────────── История ─────────────────────────
// forward decl: atomic_write_file определяется ниже (после ensure_dir),
// но вызывается уже здесь.
static bool atomic_write_file(const std::string& path, const std::string& data);

static std::string junk_filter_text(const std::string &text);

void save_history(bool silent = false) {
    try {
        json j = json::array();
        for (auto &m : G.messages) j.push_back(m);
        std::string blob = j.dump(2, ' ', false, json::error_handler_t::replace);
        if (atomic_write_file(G.history_file, blob)) {
            if (!silent) std::cout << C_YELLOW << "[История сохранена: " << G.history_file
                      << "]" << C_RESET << std::endl;
        } else {
            std::cerr << C_RED << "[Не удалось сохранить файл истории: " << G.history_file
                      << "]" << C_RESET << std::endl;
        }
    } catch (const std::exception& e) {
        std::cerr << C_RED << "[Ошибка сохранения истории: " << e.what() << "]" << C_RESET << std::endl;
    }
}

bool load_history() {
    std::ifstream f(G.history_file);
    if (!f.is_open()) return false;
    try {
        std::string content((std::istreambuf_iterator<char>(f)),
                            std::istreambuf_iterator<char>());
        if (content.empty()) return false;
        json j = json::parse(content);
        if (!j.is_array()) return false;
        std::vector<json> loaded;
        for (auto &m : j) {
            if (m.is_object()) {
                if (m.value("role", "") == "assistant" && m.contains("content") && m["content"].is_string()) {
                    m["content"] = junk_filter_text(m["content"].get<std::string>());
                }
                loaded.push_back(m);
            }
        }
        G.messages.swap(loaded);
        if (G.messages.empty() || G.messages[0].value("role", "") != "system") {
            G.messages.insert(G.messages.begin(),
                {{"role", "system"}, {"content", G.sys_prompt}});
        } else {
            // FIX(18.12): в файле сессии мог остаться старый system-промпт
            // (без суффикса субагентов) — всегда берём актуальный G.sys_prompt.
            G.messages[0]["content"] = G.sys_prompt;
        }
        std::cout << C_YELLOW << "[История загружена: " << G.messages.size()
                  << " сообщений]" << C_RESET << std::endl;
        return true;
    } catch (const std::exception &e) {
        std::cerr << C_RED << "[Ошибка загрузки истории: " << e.what() << "]" << C_RESET << std::endl;
        return false;
    }
}

std::string load_system_prompt() {
    std::ifstream f(SYSTEM_PROMPT_FILE);
    if (!f.is_open()) return "";
    std::string content((std::istreambuf_iterator<char>(f)),
                         std::istreambuf_iterator<char>());
    if (!G.fire)
        std::cout << C_YELLOW << "[Системный промпт загружен из "
                  << SYSTEM_PROMPT_FILE << "]" << C_RESET << std::endl;
    return content;
}

// ─────────────────────────── Обрезка контекста ───────────────
// compact_mode quiet UX helpers (early: only need GlobalState G)
static bool is_compact() { return G.compact_mode; }
static void note_gray(const std::string& s) {
    if (is_compact()) return;
    std::cout << C_GRAY << s << C_RESET << std::endl;
}
static void note_yellow(const std::string& s) {
    if (is_compact()) return;
    std::cout << C_YELLOW << s << C_RESET << std::endl;
}

// Единая обёртка над readline для y/n[/a]-вопросов.
// Возврат: 0 = NO (в т.ч. Ctrl+C/EOF/пустой ввод — безопасный дефолт),
//          1 = YES, 2 = ALL (только при allow_all=true, для "a/в").
static int ask_yes_no(const char* prompt, bool allow_all = false) {
    std::cout.flush(); fflush(stdout);
    // Сбрасываем ввод, набранный до вопроса (случайные нажатия во время выполнения).
    tcflush(STDIN_FILENO, TCIFLUSH);
    char* rl = readline(prompt);
    if (!rl) return 0;
    std::string ans(rl); free(rl);
    // Сбрасываем лишние символы, набранные после ответа: иначе они станут ответом на следующий блок.
    tcflush(STDIN_FILENO, TCIFLUSH);
    while (!ans.empty() && (ans.front() == ' ' || ans.front() == '\t')) ans.erase(0, 1);
    while (!ans.empty() && (ans.back() == ' ' || ans.back() == '\t' ||
                            ans.back() == '\r' || ans.back() == '\n')) ans.pop_back();
    if (ans.empty()) return 0;
    if (ans == "y" || ans == "Y" || ans == "yes" || ans == "Yes" ||
        ans == "д" || ans == "Д" || ans == "да" || ans == "Да") return 1;
    if (allow_all && (ans == "a" || ans == "A" || ans == "в" || ans == "В" ||
                      ans == "все" || ans == "Все")) return 2;
    return 0;
}

// ── Фильтр хвостового мусора (23.12.2026) ──────────────────────────────
// Модель через прокси иногда дописывает в конец строки мусор (</br>,
// обрывки DSML-тегов). Клиент раньше исполнял его как часть команды
// и сохранял в историю. Шаблоны — во внешнем файле ~/.config/sw_chat/junkfilter.txt:
//   одна строка = один шаблон; '#' — комментарий;
//   're:' — ECMAScript regex (std::regex), иначе литеральная подстрока.
// Шаблон действует как СУФФИКС строки (перед \n или концом текста):
// совпадение срезается, остальной текст строки не трогается.
// Файл читается в --junk-test и при обработке ответа/истории — правится без пересборки.
static std::vector<std::string> g_junk_literals;
static std::vector<std::regex> g_junk_regexes;
static bool g_junk_loaded = false;

static std::string junk_filter_path() {
    return get_home_dir() + "/.config/sw_chat/junkfilter.txt";
}

static void junk_filter_write_defaults(const std::string &path) {
    std::ofstream f(path);
    if (!f) return;
    f << "# Фильтр хвостового мусора в ответах модели (sw_chat).\n"
         "# Один шаблон в строке; '#' — комментарий; 're:' — ECMAScript regex, иначе литерал.\n"
         "# Шаблон — суффикс строки: совпадение в конце строки срезается.\n"
         "# Файл читается при старте/обработке ответа/истории и в --junk-test.\n"
         "</br>\n"
         "re:</[^>]{0,25}DSML[^>]{0,25}>\n";
}

static void junk_filter_load() {
    if (g_junk_loaded) return;
    g_junk_loaded = true;
    std::string path = junk_filter_path();
    {
        std::ifstream chk(path);
        if (!chk.good()) junk_filter_write_defaults(path);
    }
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        if (line.rfind("re:", 0) == 0) {
            try { g_junk_regexes.push_back(std::regex(line.substr(3))); } catch (...) {}
        } else {
            g_junk_literals.push_back(line);
        }
    }
    if (g_junk_literals.empty() && g_junk_regexes.empty()) g_junk_literals.push_back("</br>");
}

static void junk_filter_line(std::string &line) {
    for (int guard = 0; guard < 8; ++guard) {
        size_t len = line.size();
        while (len > 0 && (line[len-1] == ' ' || line[len-1] == '\t')) --len;
        size_t cut = len;
        for (const auto &lit : g_junk_literals) {
            if (lit.size() <= cut && line.compare(cut - lit.size(), lit.size(), lit) == 0) { cut -= lit.size(); break; }
        }
        if (cut == len) {
            std::string t = line.substr(0, len);
            for (const auto &re : g_junk_regexes) {
                // перебираем ВСЕ совпадения: годится только то, что кончается в конце строки
                for (std::sregex_iterator it(t.begin(), t.end(), re), end; it != end; ++it) {
                    const std::smatch &m = *it;
                    size_t e = (size_t)m.position(0) + (size_t)m.length(0);
                    if (e == len && m.length(0) > 0) { cut = (size_t)m.position(0); break; }
                }
                if (cut != len) break;
            }
        }
        if (cut == len) break;
        line.resize(cut);
    }
}

static std::string junk_filter_text(const std::string &text) {
    junk_filter_load();
    std::string out;
    out.reserve(text.size());
    size_t pos = 0;
    while (true) {
        size_t nl = text.find('\n', pos);
        std::string line = (nl == std::string::npos) ? text.substr(pos) : text.substr(pos, nl - pos);
        junk_filter_line(line);
        out += line;
        if (nl == std::string::npos) break;
        out += '\n';
        pos = nl + 1;
    }
    return out;
}

// ── Наблюдение за подозрительными ответами (DSML, сырой JSON и т.п.) ──
// [20.12.2026] Перекрёстный контроль с Ледой: пишет в ~/tmp/dsml_watch.log,
// Леда читает по ssh. Срабатывает на маркеры DSML, спецтокены, сырой JSON.
struct SuspPat { const char* s; const char* name; };
static const SuspPat kSuspBlock[] = {
    {"<|", "спецтокен <|"},
    {"invoke name=", "invoke"},
    {"<invoke", "invoke-тег"},
    {"parameter name=", "parameter"},
    {"function_call", "function_call"},
    {"antml", "antml"},
    {"chat.completion", "сырой JSON (chat.completion)"},
    {"\"choices\"", "сырой JSON (choices)"},
    {"tool_calls", "tool_calls"}
};
static const int kSuspBlockN = (int)(sizeof(kSuspBlock) / sizeof(kSuspBlock[0]));

static std::string collect_susp_hits(const std::string& text, const SuspPat* pats, int n) {
    std::string hits;
    for (int i = 0; i < n; ++i) {
        if (text.find(pats[i].s) != std::string::npos) {
            if (!hits.empty()) hits += ", ";
            hits += pats[i].name;
        }
    }
    return hits;
}

static void watch_suspicious_text(const std::string& text, const char* where) {
    if (text.empty()) return;
    static const SuspPat pats[] = {
        {"DSML", "DSML"},
        {"<|", "спецтокен <|"},
        {"invoke name=", "invoke"},
        {"<invoke", "invoke-тег"},
        {"parameter name=", "parameter"},
        {"function_call", "function_call"},
        {"antml", "antml"},
        {"chat.completion", "сырой JSON (chat.completion)"},
        {"\"choices\"", "сырой JSON (choices)"},
        {"tool_calls", "tool_calls"}
    };
    std::string hits = collect_susp_hits(text, pats, (int)(sizeof(pats) / sizeof(pats[0])));
    if (hits.empty()) return;
    // дедуп: тот же текст не пишем дважды (process_response + print_assistant_text)
    unsigned long long hsh = 5381;
    for (unsigned char c : text) hsh = ((hsh << 5) + hsh) ^ c;
    static unsigned long long last_sig = 0;
    unsigned long long sig = hsh ^ (static_cast<unsigned long long>(text.size()) << 32);
    if (sig == last_sig) return;
    last_sig = sig;

    const char* h = getenv("HOME");
    std::string logp = std::string(h ? h : "/tmp") + "/tmp/dsml_watch.log";
    {
        std::ofstream lf(logp, std::ios::app);
        if (lf) {
            time_t tt = time(nullptr); char tb[32];
            strftime(tb, sizeof tb, "%F %T", localtime(&tt));
            lf << tb << " [" << where << "] " << hits << " (" << text.size() << " B): ";
            std::string frag = text.substr(0, 300);
            for (char& c : frag) { if (c == '\n' || c == '\r') c = ' '; }
            lf << frag << "\n";
        }
    }
    // ротация: >2000 строк -> оставить последние 1000
    {
        std::ifstream rf(logp);
        std::vector<std::string> lines;
        std::string ln;
        while (std::getline(rf, ln)) lines.push_back(ln);
        rf.close();
        if (lines.size() > 2000) {
            std::ofstream wf(logp, std::ios::trunc);
            if (wf) {
                for (size_t i = lines.size() - 1000; i < lines.size(); ++i) wf << lines[i] << "\n";
            }
        }
    }
}

static void print_assistant_text(const std::string& content, bool with_header = true) {
    if (content.empty()) return;
    watch_suspicious_text(content, "print");
    {
        std::string _ph = collect_susp_hits(content, kSuspBlock, kSuspBlockN);
        if (!_ph.empty()) {
            std::cout << "\n" << C_BOLD << C_RED << "[Ассистент]: [вывод заблокирован: служебные маркеры (" << _ph << "); см. ~/tmp/dsml_watch.log]" << C_RESET << std::endl;
            return;
        }
    }
    if (G.fire || is_compact()) {
        // FIRE и compact: без заголовка [Ассистент], но через render_markdown —
        // так markdown-таблицы адаптируются под ширину экрана.
        // render_markdown в compact печатает обычный текст как есть.
        render_markdown(content);
        return;
    }
    if (with_header)
        std::cout << "\n" << C_BOLD << C_CYAN << "[Ассистент]:" << C_RESET << "\n";
    render_markdown(content);
    std::cout << std::endl;
}

void trim_messages_if_needed() {
    if (static_cast<int>(G.messages.size()) <= MAX_MESSAGES) return;

    std::vector<json> trimmed;
    int sys_idx = -1;
    for (int i = 0; i < static_cast<int>(G.messages.size()); ++i) {
        if (G.messages[i].value("role", "") == "system") { sys_idx = i; break; }
    }
    if (sys_idx >= 0) trimmed.push_back(G.messages[sys_idx]);

    int keep_count = MAX_MESSAGES - (sys_idx >= 0 ? 1 : 0);
    int start_from = static_cast<int>(G.messages.size()) - keep_count;
    if (start_from < 0) start_from = 0;

    for (int i = start_from; i < static_cast<int>(G.messages.size()); ++i) {
        if (i == sys_idx) continue;
        trimmed.push_back(G.messages[i]);
    }
    G.messages = trimmed;
    if (!is_compact()) {
        std::cout << C_GRAY << "[Контекст обрезан до " << G.messages.size()
                  << " сообщений]" << C_RESET << std::endl;
    }
}

// ─────────────────────────── Shell exec ──────────────────────
// Последний вывод bash (для /dump)
static std::string g_last_bash_result;
static std::string g_last_bash_code;

static std::string shell_escape(const std::string& s) {
    std::string result = "'";
    for (char c : s) {
        if (c == '\'') result += "'\\''";
        else result += c;
    }
    result += "'";
    return result;
}

struct ExecResult {
    std::string output;
    int exit_code = -1;
    bool timed_out = false;
    bool popen_failed = false;
    double duration_sec = 0.0;   // реальное время выполнения (сек)
};

static std::string format_exec_result(const ExecResult& er, int timeout_sec) {
    std::string body = er.output;
    while (!body.empty() && (body.back() == '\n' || body.back() == '\r' || body.back() == ' '))
        body.pop_back();
    std::string out;
    if (er.popen_failed) {
        out = "[popen failed]";
    } else if (body.empty()) {
        // A4: explicit empty output so the model does not assume failure/silence
        out = "(empty output, exit " + std::to_string(er.exit_code) + ")";
    } else {
        out = er.output;
        if (!out.empty() && out.back() != '\n') out.push_back('\n');
        // A5: always expose exit code to the model / user context
        out += "[exit: " + std::to_string(er.exit_code) + "]";
    }
    if (er.timed_out)
        out += "\n[ТАЙМАУТ: команда прервана после " + std::to_string(timeout_sec) + " сек]";
    return out;
}

ExecResult exec_with_timeout_ex(const std::string& cmd, int timeout_sec) {
    ExecResult er;
    int pipefd[2];
    if (pipe(pipefd) != 0) { er.popen_failed = true; er.exit_code = 127; return er; }

    pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]); close(pipefd[1]);
        er.popen_failed = true; er.exit_code = 127; return er;
    }

    if (pid == 0) {
        // Дочерний процесс: новая сессия/группа процессов, чтобы можно было
        // убить всё дерево одним kill(-pid). stdout+stderr → pipe.
        setsid();
        close(pipefd[0]);
        dup2(pipefd[1], STDOUT_FILENO);
        dup2(pipefd[1], STDERR_FILENO);
        if (pipefd[1] > STDERR_FILENO) close(pipefd[1]);
        // Скрываем API-ключи от подпроцесса: env/printenv или модель через
        // скрипт не должны видеть секреты в окружении.
        unsetenv("302_API_KEY");       unsetenv("OPENAI_API_KEY");
        unsetenv("ANTHROPIC_API_KEY"); unsetenv("OPENROUTER_API_KEY");
        unsetenv("GEMINI_API_KEY");    unsetenv("GOOGLE_API_KEY");
        unsetenv("GROQ_API_KEY");      unsetenv("MISTRAL_API_KEY");
        // bash первым: /bin/sh на Ubuntu = dash, и bashism'ы (PIPESTATUS,
        // массивы, [[ ]]) там падают с "Bad substitution" и теряют вывод.
        execl("/system/bin/bash", "bash", "-c", cmd.c_str(), static_cast<char*>(nullptr));
        execl("/system/bin/sh",   "sh",   "-c", cmd.c_str(), static_cast<char*>(nullptr));
        execl("/bin/bash",        "bash", "-c", cmd.c_str(), static_cast<char*>(nullptr));
        execl("/bin/sh",          "sh",   "-c", cmd.c_str(), static_cast<char*>(nullptr));
        _exit(127);
    }

    // Родитель: читаем с poll() короткими слайсами — гарантирует
    // реакцию на Ctrl+C (g_stream_abort) в течение ~200 мс.
    close(pipefd[1]);
    int fd = pipefd[0];
    std::string outp;
    char buf[4096];
    struct timespec start;
    clock_gettime(CLOCK_MONOTONIC, &start);
    bool timed_out = false, interrupted = false, child_done = false;

    while (true) {
        if (g_stream_abort) { interrupted = true; break; }
        struct pollfd pfd;
        pfd.fd = fd; pfd.events = POLLIN; pfd.revents = 0;
        int pr = poll(&pfd, 1, 200);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pr == 0) {
            struct timespec now;
            clock_gettime(CLOCK_MONOTONIC, &now);
            double elapsed = static_cast<double>((now.tv_sec - start.tv_sec)) +
                             static_cast<double>((now.tv_nsec - start.tv_nsec)) / 1e9;
            if (elapsed >= static_cast<double>(timeout_sec)) { timed_out = true; break; }
            continue;
        }
        ssize_t r = read(fd, buf, sizeof(buf));
        if (r < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (r == 0) { child_done = true; break; }
        outp.append(buf, static_cast<size_t>(r));
        if (outp.size() > static_cast<size_t>(MAX_CMD_OUTPUT) * CMD_OUTPUT_HARD_CAP_MULT) break; // защита от ^C-спама
    }

    // Прибираем дочернее дерево, если оно ещё живо.
    int status = 0;
    if (!child_done) {
        kill(-pid, SIGTERM);
        for (int i = 0; i < 10; ++i) {
            pid_t w = waitpid(pid, &status, WNOHANG);
            if (w == pid) { child_done = true; break; }
            if (w < 0 && errno == ECHILD) { child_done = true; break; }
            struct timespec ts; ts.tv_sec = 0; ts.tv_nsec = 50L*1000*1000;
            nanosleep(&ts, nullptr);
        }
        if (!child_done) {
            kill(-pid, SIGKILL);
        }
    }
    // добираем вывод, что остался в буфере pipe
    while (true) {
        ssize_t r = read(fd, buf, sizeof(buf));
        if (r <= 0) break;
        outp.append(buf, static_cast<size_t>(r));
        if (outp.size() > static_cast<size_t>(MAX_CMD_OUTPUT) * CMD_OUTPUT_HARD_CAP_MULT) break;
    }
    // FIX(BUG1): всегда дожидаемся завершения ребёнка, чтобы получить
    // корректный status. Раньше при нормальном выходе (read()==0 ->
    // child_done=true) этот waitpid пропускался и exit_code всегда был 0.
    for (;;) {
        pid_t w = waitpid(pid, &status, 0);
        if (w == pid) break;
        if (w < 0 && errno == EINTR) continue;
        break; // ECHILD (уже убран) или другая ошибка
    }
    close(fd);

    if (WIFEXITED(status)) {
        er.exit_code = WEXITSTATUS(status);
        if (er.exit_code == 124) er.timed_out = true;
    } else if (WIFSIGNALED(status)) {
        er.exit_code = 128 + WTERMSIG(status);
    } else {
        er.exit_code = -1;
    }
    er.timed_out = er.timed_out || timed_out;
    if (interrupted) er.exit_code = 130; // 128 + SIGINT

    {
        struct timespec end; clock_gettime(CLOCK_MONOTONIC, &end);
        er.duration_sec = static_cast<double>((end.tv_sec - start.tv_sec)) +
                          static_cast<double>((end.tv_nsec - start.tv_nsec)) / 1e9;
        if (er.duration_sec < 0) er.duration_sec = 0;
    }

    if (outp.size() > static_cast<size_t>(MAX_CMD_OUTPUT)) {
        size_t cut = MAX_CMD_OUTPUT;
        while (cut > 0 && (outp[cut] & 0xC0) == 0x80) --cut;
        outp = outp.substr(0, cut) +
               "\n[...вывод обрезан, превышен лимит " +
               std::to_string(MAX_CMD_OUTPUT) + " байт...]";
    }
    er.output = outp;
    if (interrupted)
        er.output += "\n[ПРЕРВАНО пользователем (Ctrl+C)]";
    return er;
}

// back-compat wrapper
std::string exec_with_timeout(const std::string& cmd, int timeout_sec) {
    return format_exec_result(exec_with_timeout_ex(cmd, timeout_sec), timeout_sec);
}

// ─────────────────────────── Голос (Termux API) ──────────────
static bool have_termux_api(const std::string& cmd) {
    const char* pfx = getenv("PREFIX");
    std::string base = pfx ? std::string(pfx) : std::string("/usr");
    return access((base + "/bin/" + cmd).c_str(), X_OK) == 0;
}

// Termux-окружение (PREFIX=/data/data/com.termux/files/usr, TERMUX_VERSION).
static bool is_termux_env() {
    const char* pfx = getenv("PREFIX");
    if (pfx && std::string(pfx).find("termux") != std::string::npos) return true;
    const char* tv = getenv("TERMUX_VERSION");
    return tv && *tv;
}

// Речь → текст (termux-speech-to-text отдаёт JSON {"text":"..."}).
static std::string voice_recognize() {
    if (!have_termux_api("termux-speech-to-text")) return "";
    g_stream_abort = 0;
    g_in_bash = 1;   // Ctrl+C прерывает распознавание, не программу
    ExecResult er = exec_with_timeout_ex("termux-speech-to-text", 30);
    g_in_bash = 0;
    g_stream_abort = 0;
    if (er.timed_out || er.exit_code != 0) return "";
    std::string out = er.output;
    while (!out.empty() && (out.back()=='\n'||out.back()=='\r'||out.back()==' ')) out.pop_back();
    if (out.empty() || out[0] != '{') return "";
    try {
        auto j = json::parse(out);
        if (j.is_object() && j.count("text") && j["text"].is_string())
            return sanitize_utf8(j["text"].get<std::string>());
    } catch (...) {}
    return "";
}

// Очистка markdown/кода для озвучки.
static std::string strip_for_tts(const std::string& s, bool first_paragraph_only = false) {
    std::string out;
    out.reserve(s.size());
    std::istringstream ss(s);
    std::string line;
    bool in_code = false;
    while (std::getline(ss, line)) {
        if (!line.empty() && line.back()=='\r') line.pop_back();
        if (line.size() >= 3 && line.substr(0,3) == "```") { in_code = !in_code; continue; }
        if (in_code) continue;
        if (line.empty()) {
            if (first_paragraph_only && !out.empty()) break;
            continue;
        }
        if (line[0]=='#' || line[0]=='|' || line[0]=='>') continue;
        size_t st = 0;
        while (st < line.size() && (line[st]==' '||line[st]=='\t')) ++st;
        if (st+1 < line.size() && (line[st]=='-'||line[st]=='*') && line[st+1]==' ') st += 2;
        {
            size_t q = st;
            while (q < line.size() && line[q]>='0' && line[q]<='9') ++q;
            if (q > st && q+1 < line.size() && line[q]=='.' && line[q+1]==' ') st = q+2;
        }
        std::string clean;
        for (size_t i = st; i < line.size(); ++i) {
            char c = line[i];
            if (c=='`'||c=='*'||c=='_'||c=='#'||c=='['||c==']'||c=='('||c==')') continue;
            clean += c;
        }
        while (!clean.empty() && clean.back()==' ') clean.pop_back();
        if (clean.empty()) continue;
        out += clean;
        out += ". ";
    }
    const size_t MAX_TTS = 800;
    if (out.size() > MAX_TTS) {
        size_t cut = MAX_TTS;
        while (cut>0 && (static_cast<unsigned char>(out[cut])&0xC0)==0x80) --cut;
        out = out.substr(0, cut) + "...";
    }
    return out;
}

// Озвучка в фоне (не блокирует интерфейс).
static void voice_speak(const std::string& text) {
    if (text.empty()) return;
    if (!have_termux_api("termux-tts-speak")) return;
    std::string cmd = "termux-tts-speak";
    if (!G.voice_engine.empty())  cmd += " -e " + shell_escape(G.voice_engine);
    if (!G.voice_lang.empty())    cmd += " -l " + shell_escape(G.voice_lang);
    if (!G.voice_region.empty())  cmd += " -n " + shell_escape(G.voice_region);
    if (!G.voice_variant.empty()) cmd += " -v " + shell_escape(G.voice_variant);
    if (G.voice_pitch != 1.0) { char b[32]; snprintf(b, sizeof(b), " -p %.2f", G.voice_pitch); cmd += b; }
    if (G.voice_rate  != 1.0) { char b[32]; snprintf(b, sizeof(b), " -r %.2f", G.voice_rate);  cmd += b; }
    if (!G.voice_stream.empty())  cmd += " -s " + shell_escape(G.voice_stream);
    cmd += " " + shell_escape(text) + " </dev/null >/dev/null 2>&1 &";
    int tts_rc = system(cmd.c_str()); (void)tts_rc;   // фон, статус не важен
}

// Выполняет один bash-блок с подтверждением
// ─────────────────────────── FIRE: фильтр опасных команд ─────
// Строгость задаётся G.fire_level (команда /FIRE N):
//   0 — только hard-stop: rm -rf /|~, mkfs, dd of=/dev/*, fork-bomb
//   1 — + системные каталоги, глобальные chmod/chown, shutdown/reboot/kill-all
//   2 — + эксфильтрация (curl/wget upload), remote-exec (nc -e, bash -c, eval)
//   3 — + секретные пути (.ssh, .env, *key, id_rsa, .bash_history, .gnupg)
//   4 — + подстановки $() и бэктики (можно спрятать любую команду)
//   5 — + whitelist: 1-й токен каждого сегмента должен быть из FIRE_SAFE_CMDS

static std::string danger_canon(const std::string& cmd) {
    std::string c;
    c.reserve(cmd.size());
    bool prev_sp = false;
    for (char ch : cmd) {
        if (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') {
            if (!c.empty() && !prev_sp) c += ' ';
            prev_sp = true;
        } else if (ch == '"' || ch == '\'') {
            continue;
        } else {
            c += static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            prev_sp = false;
        }
    }
    while (!c.empty() && c.back() == ' ') c.pop_back();
    auto repl = [](std::string& s, const std::string& from, const std::string& to) {
        size_t p = 0;
        while ((p = s.find(from, p)) != std::string::npos) {
            s.replace(p, from.size(), to);
            p += to.size();
        }
    };
    repl(c, "${home}", "~");
    repl(c, "$home",   "~");
    return c;
}

static bool c_has_any(const std::string& c, const char* const* pats) {
    for (const char* const* p = pats; *p; ++p)
        if (c.find(*p) != std::string::npos) return true;
    return false;
}

// Проверка "tok + (space | EOL)". Нужна, чтобы "rm -rf /" не матчил "rm -rf /home"
// и "rm -rf ~" не матчил "rm -rf ~/Downloads".
static bool c_has_word(const std::string& c, const char* tok) {
    size_t tl = std::strlen(tok);
    size_t p = 0;
    while ((p = c.find(tok, p)) != std::string::npos) {
        size_t after = p + tl;
        // Границей слова считается любой разделитель команд, а не только
        // пробел: иначе "rm -rf /;" и "rm -rf /|cat" проходили фильтр.
        if (after >= c.size()) return true;
        char ch = c[after];
        if (ch == ' ' || ch == ';' || ch == '|' || ch == '&' ||
            ch == ')' || ch == '(' || ch == '`' || ch == '>' || ch == '<')
            return true;
        p = after;
    }
    return false;
}

static bool danger_hardstop(const std::string& c) {
    // rm-паттерны — ПО ГРАНИЦЕ СЛОВА: "rm -rf /" не матчит "rm -rf /home".
    static const char* words[] = {
        "rm -rf /", "rm -fr /",
        "rm -rf /*", "rm -fr /*",
        "rm -rf ~", "rm -fr ~",
        "rm -rf ~/*", "rm -fr ~/*",
        "rm -rf .", "rm -fr .",
        "rm -rf --no-preserve-root", "rm -fr --no-preserve-root",
        // chmod/chown: только корень, не /var/www и т.п.
        "chmod -r 777 /", "chmod 777 -r /",
        "chown -r /",     "chown -r /*",
        nullptr
    };
    for (const char* const* p = words; *p; ++p)
        if (c_has_word(c, *p)) return true;

    static const char* pats[] = {
        ":(){", ": (){", ":() {",
        "mkfs", "wipefs", "blkdiscard",
        "of=/dev/", "of=/dev",
        "> /dev/sd", "> /dev/nvme", "> /dev/mmcblk",
        "> /dev/hd", "> /dev/da", "> /dev/vd", "> /dev/xvd",
        "> /etc/", "> /boot/", "> /sys/", "> /proc/",
        "shutdown", "reboot", "halt", "poweroff", "init 0", "init 6",
        "find / -delete", "find / -exec rm",
        nullptr
    };
    if (c_has_any(c, pats)) return true;
    if (c.find("dd ") != std::string::npos && c.find("of=") != std::string::npos) return true;
    return false;
}

static bool danger_system(const std::string& c) {
    // Удаление целых системных деревьев (не подкаталогов) — по границе слова.
    static const char* words[] = {
        "rm -rf /home", "rm -fr /home",
        "rm -rf /var",  "rm -fr /var",
        "rm -rf /usr",  "rm -fr /usr",
        "rm -rf /etc",  "rm -fr /etc",
        "rm -rf /opt",  "rm -fr /opt",
        "rm -rf /srv",  "rm -fr /srv",
        "rm -rf /bin",  "rm -fr /bin",
        "rm -rf /lib",  "rm -fr /lib",
        "rm -rf ~/",    "rm -fr ~/",
        "chmod -r 000 /",
        nullptr
    };
    for (const char* const* p = words; *p; ++p)
        if (c_has_word(c, *p)) return true;

    static const char* pats[] = {
        "shred",
        "kill -9 -1", "killall5",
        nullptr
    };
    return c_has_any(c, pats);
}

static bool danger_exfil_remote(const std::string& c) {
    if (c.find("| sh")   != std::string::npos) return true;
    if (c.find("|sh")    != std::string::npos) return true;
    if (c.find("| bash") != std::string::npos) return true;
    if (c.find("|bash")  != std::string::npos) return true;
    if (c.find("curl") != std::string::npos) {
        if (c.find(" -d ") != std::string::npos || c.find("--data") != std::string::npos ||
            c.find(" -f ") != std::string::npos || c.find("--form") != std::string::npos ||
            c.find(" -t ") != std::string::npos || c.find("--upload-file") != std::string::npos ||
            c.find(" -x post") != std::string::npos || c.find(" -x put") != std::string::npos ||
            c.find(" -x patch") != std::string::npos || c.find(" -x delete") != std::string::npos)
            return true;
    }
    if (c.find("wget") != std::string::npos) {
        if (c.find("--post-data") != std::string::npos ||
            c.find("--post-file") != std::string::npos ||
            c.find("--method=post") != std::string::npos) return true;
    }
    if ((c.find("nc ") != std::string::npos || c.find("netcat ") != std::string::npos) &&
        (c.find(" -e ") != std::string::npos || c.find(" -c ") != std::string::npos ||
         c.find("--exec") != std::string::npos)) return true;
    static const char* pats[] = {
        "bash -c", "sh -c",
        "python -c", "python3 -c",
        "perl -e", "ruby -e", "node -e",
        "eval ", "source ", ". /",
        nullptr
    };
    return c_has_any(c, pats);
}

static bool danger_secrets(const std::string& c) {
    static const char* pats[] = {
        "302_key", "api_key", "apikey",
        ".ssh/", ".gnupg/", ".aws/", ".netrc", ".msmtprc", ".pgpass", ".env",
        "id_rsa", "id_ed25519", "id_dsa", "id_ecdsa",
        ".bash_history", ".my.cnf", ".git-credentials", "credentials",
        nullptr
    };
    return c_has_any(c, pats);
}

static const std::unordered_set<std::string> FIRE_SAFE_CMDS = {
    "ls","cat","head","tail","wc","grep","egrep","fgrep","rg","awk","sed",
    "sort","uniq","cut","tr","nl","column","diff","cmp","patch","test","[",
    "find","tree","file","stat","readlink","realpath","which","type","command",
    "md5sum","sha1sum","sha256sum","cksum","base64","xxd","od","hexdump",
    "echo","printf","pwd","date","whoami","id","uname","df","du","free",
    "uptime","ps","pgrep","sleep","timeout","true","false","env","set","export","unset",
    "mkdir","touch","cp","mv","ln","install",
    "g++","gcc","clang++","clang","cc","c++","make","cmake","ninja",
    "git","tar","gzip","gunzip","bzip2","bunzip2","xz","unxz","zip","unzip",
    "curl","wget","ping","dig","nslookup","host",
    "sw_chat"
};

static std::string fire_first_token(const std::string& cmd) {
    std::string c; c.reserve(cmd.size());
    bool prev_space = true;
    for (char ch : cmd) {
        if (ch == '\n' || ch == '\r' || ch == '\t') {
            if (!prev_space) c += ' ';
            prev_space = true; continue;
        }
        if (ch == ' ') { if (!prev_space) c += ' '; prev_space = true; continue; }
        c += ch; prev_space = false;
    }
    size_t i = 0;
    while (i < c.size()) {
        while (i < c.size() && c[i] == ' ') ++i;
        if (i >= c.size()) break;
        size_t sp = c.find(' ', i);
        std::string tok = (sp == std::string::npos) ? c.substr(i) : c.substr(i, sp - i);
        size_t eq = tok.find('=');
        bool is_assign = false;
        if (eq != std::string::npos && eq > 0) {
            bool ok = true;
            for (size_t j = 0; j < eq; ++j) {
                char ch = tok[j];
                if (!((ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') ||
                      (ch >= '0' && ch <= '9') || ch == '_')) { ok = false; break; }
            }
            is_assign = ok;
        }
        if (!is_assign) {
            std::string lo; lo.reserve(tok.size());
            for (char ch : tok) lo += static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            size_t slash = lo.rfind('/');
            if (slash != std::string::npos) lo = lo.substr(slash + 1);
            return lo;
        }
        if (sp == std::string::npos) break;
        i = sp + 1;
    }
    return "";
}

static bool fire_needs_confirm(const std::string& bash_code) {
    const std::string c = danger_canon(bash_code);
    const int L = G.fire_level;

    if (danger_hardstop(c))        return true;
    if (L < 1)                     return false;
    if (danger_system(c))          return true;
    if (L < 2)                     return false;
    if (danger_exfil_remote(c))    return true;
    if (L < 3)                     return false;
    if (danger_secrets(c))         return true;
    if (L < 4)                     return false;
    if (bash_code.find("$(")  != std::string::npos) return true;
    if (bash_code.find('`')   != std::string::npos) return true;
    if (L < 5)                     return false;

    std::string cur;
    auto check_seg = [](const std::string& seg) -> bool {
        std::string first = fire_first_token(seg);
        if (first.empty()) return true;
        return FIRE_SAFE_CMDS.find(first) != FIRE_SAFE_CMDS.end();
    };
    for (size_t k = 0; k < bash_code.size(); ++k) {
        char ch = bash_code[k];
        if (ch == ';' || ch == '|' || ch == '&' || ch == '\n') {
            if (!check_seg(cur)) return true;
            cur.clear();
        } else if (ch != '\r') {
            cur += ch;
        }
    }
    if (!cur.empty() && !check_seg(cur)) return true;
    return false;
}

// local_autorun — флаг "запустить без вопросов до конца цепочки":
// действует на все блоки текущего пакета И на последующие ответы модели
// в рамках одной bash-цепочки. Не трогает G.autorun (это отдельный глобальный флаг).
std::string execute_single_bash(const std::string &bash_code, int idx, int total, bool &local_autorun) {
    if (total > 1 && !G.fire)
        std::cout << C_YELLOW << "[Bash блок " << (idx+1) << "/" << total << "]" << C_RESET << std::endl;
    // ── DRY-RUN: не выполняем, только показываем ──
    if (g_dry_run) {
        std::cout << C_CYAN << "[DRY-RUN: команда не выполнена]" << C_RESET << std::endl;
        if (!is_compact()) {
            std::cout << C_GRAY << "--- команда ---" << C_RESET << std::endl;
            std::cout << C_CODE_FG << bash_code << C_RESET << std::endl;
            std::cout << C_GRAY << "--- конец ---" << C_RESET << std::endl;
        }
        std::string preview = "[DRY-RUN: команда НЕ выполнена. Блок " +
                              std::to_string(idx+1) + "/" + std::to_string(total) +
                              "]\n```bash\n" + bash_code + "\n```";
        g_last_bash_result = preview;
        g_last_bash_code   = bash_code;
        return preview;
    }

    // FIRE: выполняем молча; опасные команды — исключение.
    if (G.fire) {
        if (fire_needs_confirm(bash_code)) {
            // Показываем саму команду — иначе пользователь не понимает,
            // ЧТО именно он одобряет или отклоняет.
            std::cout << std::endl << C_RED << C_BOLD
                      << "⚠ FIRE: подозрительная команда" << C_RESET << std::endl;
            std::cout << C_GRAY << "--- команда ---" << C_RESET << std::endl;
            std::cout << C_CODE_FG << bash_code << C_RESET << std::endl;
            std::cout << C_GRAY << "--- конец ---" << C_RESET << std::endl;
            std::cout << C_RED << "Всё равно выполнить? " << C_RESET << std::flush;
            if (ask_yes_no(C_RED "(y/n) " C_RESET) != 1) {
                std::cout << C_RED << "[FIRE: подозрительная команда отклонена]" << C_RESET << std::endl;
                return "[Пользователь отказался выполнять эту команду]";
            }
        }
    } else if (!G.autorun && !local_autorun) {
        // 'a' (выполнить без вопросов до конца цепочки) предлагаем только когда
        // в текущем ответе блоков больше одного — иначе это лишний вариант.
        // Если 'a' нажато, флаг local_autorun живёт до конца всей bash-цепочки
        // (объявлен в process_response), а не только текущего ответа.
        const char* prompt;
        if (is_compact()) {
            // Короткий режим: только минимальная подсказка. Русские д/н/в
            // всё равно принимаются обработчиком ниже.
            prompt = (total > 1) ? C_YELLOW "(y/n/a) " C_RESET
                                 : C_YELLOW "(y/n) " C_RESET;
        } else {
            prompt = (total > 1)
                ? C_YELLOW "[Выполнить команду? (y/n/a-все|д/н/в)]: " C_RESET
                : C_YELLOW "[Выполнить команду? (y/n | д/н)]: " C_RESET;
        }
        int rc = ask_yes_no(prompt, /*allow_all=*/(total > 1));
        if (rc == 2) {
            local_autorun = true;
        } else if (rc != 1) {
            if (!is_compact())
                std::cout << C_RED << "[Блок " << (idx+1) << " пропущен]" << C_RESET << std::endl;
            return "[Пользователь отказался выполнять эту команду]";
        }
    } else if (!G.fire && !is_compact()) {
        if (total > 1)
            std::cout << C_YELLOW << "[Autorun: выполняю блок " << (idx+1) << "]" << C_RESET << std::endl;
        else
            std::cout << C_YELLOW << "[Autorun: выполняю автоматически]" << C_RESET << std::endl;
        std::cout << C_YELLOW << "[Выполняю...]" << C_RESET << std::endl;
    }
    // Помечаем, что идёт bash: Ctrl+C прервёт команду, а не всю программу.
    g_stream_abort = 0;
    g_in_bash = 1;
    ExecResult er = exec_with_timeout_ex(bash_code, CMD_TIMEOUT);
    g_in_bash = 0;
    g_stream_abort = 0;
    std::string result = format_exec_result(er, CMD_TIMEOUT);
    g_last_bash_result = result;
    g_last_bash_code = bash_code;

    // ── Всегда показываем результат/статус (даже при nores) ──
    // Строка "тела" без служебных хвостов [exit: N] и таймаута.
    std::string body = er.output;
    while (!body.empty() && (body.back() == '\n' || body.back() == '\r' || body.back() == ' '))
        body.pop_back();
    bool empty_out = body.empty();
    bool interrupted = (er.exit_code == 130);

    // Цвет статуса
    const char* stat_color = interrupted ? C_YELLOW
                           : (er.exit_code == 0 ? C_GREEN : C_RED);

    // В FIRE — полное молчание про bash (код/результат/статус).
    // Вне FIRE — либо компакт, либо полный вывод. nores глушит только вывод
    // тела команды, но статус (exit/таймаут/прервано) остаётся видимым.
    if (!G.fire) {
        if (is_compact()) {
            if (!G.nores && !result.empty()) {
                std::cout << result;
                if (result.back() != char(10)) std::cout << char(10);
            } else if (interrupted) {
                std::cout << C_YELLOW << "[прервано]" << C_RESET << std::endl;
            } else if (er.timed_out) {
                std::cout << C_YELLOW << "[таймаут]" << C_RESET << std::endl;
            } else if (er.exit_code != 0) {
                std::cout << C_RED << "[exit " << er.exit_code << "]" << C_RESET << std::endl;
            }
        } else {
            if (!G.nores) {
                if (empty_out && !interrupted && !er.timed_out && er.exit_code == 0)
                    std::cout << C_BLUE << "[Результат]: (пусто)" << C_RESET << std::endl;
                else
                    std::cout << C_BLUE << "[Результат]:\n" << result << C_RESET << std::endl;
            }
            char dur[32];
            snprintf(dur, sizeof(dur), "%.2fс", er.duration_sec);
            std::string state;
            if (interrupted)          state = "прервано";
            else if (er.timed_out)    state = "таймаут";
            else if (empty_out)       state = "нет вывода";
            else                      state = std::to_string(body.size()) + " байт";
            std::cout << C_GRAY << "[готово: exit " << C_RESET
                      << stat_color << er.exit_code << C_RESET
                      << C_GRAY << " · " << state << " · " << dur << "]"
                      << C_RESET << std::endl;
        }
    }
    return result;
}


// ─────────────────────────── Спиннер ─────────────────────────
// Thread-safe: поток спиннера пишет ТОЛЬКО в stderr через write() (async-safe),
// основной поток во время curl_easy_perform в stdout/stderr не пишет.
static std::atomic<bool> g_spinner_run{false};

static void spinner_loop(std::string model) {
    static const char* frames[] = {
        "\xe2\xa0\x8b","\xe2\xa0\x99","\xe2\xa0\xb9","\xe2\xa0\xb8",
        "\xe2\xa0\xbc","\xe2\xa0\xb4","\xe2\xa0\xa6","\xe2\xa0\xa7",
        "\xe2\xa0\x87","\xe2\xa0\x8f"
    };
    int idx = 0;
    while (g_spinner_run.load(std::memory_order_relaxed)) {
        std::string line = std::string("\r") + C_CYAN + frames[idx % 10] +
                           C_RESET + C_GRAY + " размышляю " + C_YELLOW +
                           "[" + model + "]" + C_RESET + "\033[K";
        ssize_t r = ::write(STDERR_FILENO, line.data(), line.size());
        (void)r;
        idx++;
        std::this_thread::sleep_for(std::chrono::milliseconds(90));
    }
    const char* clr = "\r\033[K";
    ssize_t r = ::write(STDERR_FILENO, clr, 5); (void)r;
}

static std::thread g_spinner_thread;
static void spinner_start(const std::string &model) {
    if (is_compact()) return; // quiet
    if (g_spinner_run.load()) return;
    g_spinner_run.store(true);
    g_spinner_thread = std::thread(spinner_loop, model);
}
static void spinner_stop() {
    if (!g_spinner_run.load()) return;
    g_spinner_run.store(false);
    if (g_spinner_thread.joinable()) g_spinner_thread.join();
}

// ─────────────────────────── API запрос ──────────────────────
// Возвращает full_content или "" при ошибке/прерывании
// aborted — true если пользователь прервал Ctrl+C
// Простой callback для накопления ответа
static size_t WriteCallback(void *contents, size_t size, size_t nmemb, void *userp) {
    if (g_stream_abort) return 0;
    std::string *buf = static_cast<std::string*>(userp);
    buf->append(static_cast<char*>(contents), size * nmemb);
    return size * nmemb;
}

// Progress-колбэк libcurl: вызывается регулярно (в т.ч. в фазе ожидания
// соединения/первого байта). Возврат != 0 немедленно прерывает transfer.
// Это основной способ отреагировать на Ctrl+C до прихода данных.
// Состояние одного HTTP-обмена. Живёт в do_attempt, но progress-колбэк
// глобальный — поэтому struct вынесен наружу и передаётся через XFERINFODATA.
struct StreamState {
    std::string full_content;
    bool header_cleared = false;
    int retry_after = -1;   // из заголовка Retry-After, если сервер прислал
    // Шаг 4: учёт тишины.
    std::chrono::steady_clock::time_point started_at;
    std::chrono::steady_clock::time_point last_progress_at;
    bool got_any = false;        // хоть один байт (заголовок или тело)
    bool timed_out = false;      // обрыв сделан нашим таймаутом, не Ctrl+C
    const char* timeout_reason = nullptr;

    void reset() {
        full_content.clear();
        header_cleared = false;
        retry_after = -1;
        got_any = false;
        timed_out = false;
        timeout_reason = nullptr;
        started_at = std::chrono::steady_clock::now();
        last_progress_at = started_at;
    }
    void note_progress() {
        got_any = true;
        last_progress_at = std::chrono::steady_clock::now();
    }
};

static int curl_progress_cb(void* clientp, curl_off_t /*dltotal*/, curl_off_t /*dlnow*/,
                            curl_off_t /*ultotal*/, curl_off_t /*ulnow*/) {
    if (g_stream_abort) return 1;
    StreamState* st = static_cast<StreamState*>(clientp);
    if (!st) return 0;
    const auto now = std::chrono::steady_clock::now();
    const long since_start = static_cast<long>(
        std::chrono::duration_cast<std::chrono::seconds>(now - st->started_at).count());
    const long since_progress = static_cast<long>(
        std::chrono::duration_cast<std::chrono::seconds>(now - st->last_progress_at).count());
    if (!st->got_any && since_start >= CURL_FIRST_BYTE_TIMEOUT_S) {
        st->timed_out = true;
        st->timeout_reason = "first-byte";
        return 1;
    }
    if (st->got_any && since_progress >= CURL_IDLE_TIMEOUT_S) {
        st->timed_out = true;
        st->timeout_reason = "idle";
        return 1;
    }
    return 0;
}

// RAII для popen: Pike/Pclose. Гарантирует pclose даже при раннем return.
struct PopenDeleter { void operator()(FILE* f) const { if (f) pclose(f); } };
using PopenPtr = std::unique_ptr<FILE, PopenDeleter>;

// RAII для libcurl: гарантирует cleanup/free_all даже при исключениях
// и на ранних return. См. do_api_request / cmd_update / refresh_models_from_api.
struct CurlDeleter  { void operator()(CURL* c) const        { if (c) curl_easy_cleanup(c);    } };
struct SlistDeleter { void operator()(curl_slist* l) const  { if (l) curl_slist_free_all(l);  } };
using CurlPtr  = std::unique_ptr<CURL, CurlDeleter>;
using SlistPtr = std::unique_ptr<curl_slist, SlistDeleter>;

// ──────────────────── Директории и конфиг ────────────────────
// Рекурсивно создаёт директорию вместе с родителями (аналог `mkdir -p`).
// Нужно для портируемости: на Linux ~/.config может отсутствовать.
// Атомарная запись: сначала пишем во временный файл рядом, затем rename(2).
// rename в пределах одной FS атомарен: либо читатель видит старую версию,
// либо сразу новую — «полубитого» JSON не остаётся (важно для config/history).
static bool atomic_write_file(const std::string& path, const std::string& data) {
    std::string tmp = path + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f.is_open()) return false;
        f.write(data.data(), static_cast<std::streamsize>(data.size()));
        f.flush();
        if (!f.good()) { f.close(); std::remove(tmp.c_str()); return false; }
    }
    chmod(tmp.c_str(), 0600);   // приватность: история/конфиг не читаемы группой и остальными
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        std::remove(tmp.c_str());
        return false;
    }
    chmod(path.c_str(), 0600);  // и после атомарной замены держим 0600
    return true;
}

// ── Журнал транзакции (inflight) ─────────────────────────────
// Лёгкий маркер незавершённого обмена: sent (запрос ушёл) / received
// (ответ получен в память). Позволяет после обрыва отличить «ответ
// потерян» от «запрос не ушёл», а не молча дублировать отправку.
// Никаких полных снимков контекста — только текст запроса.
static void inflight_write(const std::string& state, const std::string& text) {
    try {
        json j;
        j["state"]   = state;
        j["time"]    = static_cast<long>(time(nullptr));
        j["session"] = G.session_name;
        j["text"]    = text;
        std::string blob = j.dump(2, ' ', false, json::error_handler_t::replace);
        atomic_write_file(INFLIGHT_FILE, blob);
    } catch (...) {}
}
static void inflight_clear() {
    if (!INFLIGHT_FILE.empty()) std::remove(INFLIGHT_FILE.c_str());
}
static bool inflight_load(json& out);   // определена ниже
// При старте: если остался незакрытый журнал — сказать честно, что было.
static void announce_inflight() {
    json j;
    if (!inflight_load(j)) return;
    std::string state = j.value("state", std::string("?"));
    std::string text  = j.value("text",  std::string());
    long t = j.value("time", 0L);
    std::string when;
    if (t > 0) {
        time_t tt = static_cast<time_t>(t);
        struct tm tmv; localtime_r(&tt, &tmv);
        char buf[32];
        std::strftime(buf, sizeof(buf), "%d.%m %H:%M", &tmv);
        when = buf;
    }
    std::string first = text.substr(0, 120);
    for (char& ch : first) if (ch == '\n') ch = ' ';
    std::cout << C_YELLOW
              << "[!] Незавершённый запрос (" << when << ", состояние: " << state << ")."
              << C_RESET << "\n";
    if (!first.empty())
        std::cout << C_GRAY << "    Текст: " << first
                  << (text.size() > 120 ? "..." : "") << C_RESET << "\n";
    if (state == "sent")
        std::cout << C_YELLOW
                  << "    Ответ не зафиксирован — связь оборвалась или процесс снят. /retry повторит (учти возможный дубль)."
                  << C_RESET << "\n";
    else
        std::cout << C_YELLOW
                  << "    Ответ был получен, но история не записана — проверь /history."
                  << C_RESET << "\n";
    std::cout << C_GRAY << "    Журнал: " << INFLIGHT_FILE
              << "  (/context покажет, /retry повторит; закрывается сам)" << C_RESET << std::endl;
}

static void inflight_mark(const std::string& state) {
    json j;
    if (inflight_load(j)) {
        j["state"] = state;
        j["time"]  = static_cast<long>(time(nullptr));
        atomic_write_file(INFLIGHT_FILE, j.dump(2, ' ', false, json::error_handler_t::replace));
    }
}
static bool inflight_load(json& out) {
    if (INFLIGHT_FILE.empty()) return false;
    std::ifstream f(INFLIGHT_FILE);
    if (!f.is_open()) return false;
    try {
        std::string content((std::istreambuf_iterator<char>(f)),
                            std::istreambuf_iterator<char>());
        if (content.empty()) return false;
        out = json::parse(content);
        return out.is_object();
    } catch (...) { return false; }
}


static void ensure_dir(const std::string& path) {
    if (path.empty()) return;
    struct stat st;
    if (stat(path.c_str(), &st) == 0) return;   // уже есть
    std::string parent = path;
    size_t slash = parent.find_last_of('/');
    if (slash != std::string::npos && slash > 0) {
        parent = parent.substr(0, slash);
        struct stat pst;
        if (stat(parent.c_str(), &pst) != 0) ensure_dir(parent);  // создать родителя
    }
    mkdir(path.c_str(), 0755);
}
static void init_paths() {
    std::string home = get_home_dir();
    CONFIG_DIR     = home + "/.config/sw_chat";
    CONFIG_FILE    = CONFIG_DIR + "/config.json";
    SESSIONS_DIR   = CONFIG_DIR + "/sessions";
    HISTORY_FILE   = SESSIONS_DIR + "/" + G.session_name + ".json";
    INFLIGHT_FILE  = CONFIG_DIR + "/inflight.json";
    READLINE_HIST_FILE = CONFIG_DIR + "/.readline_history";
    MODELS_CACHE_FILE = CONFIG_DIR + "/models.json";
    ensure_dir(CONFIG_DIR); ensure_dir(SESSIONS_DIR);
    SUBAGENTS_ROOT = CONFIG_DIR + "/subagents";
    ensure_dir(SUBAGENTS_ROOT);
    chmod(SUBAGENTS_ROOT.c_str(), 0700);
    G.history_file = HISTORY_FILE;
}
static std::string normalize_api_base(std::string u) {
    while (!u.empty() && (u.back() == '/' || u.back() == ' ')) u.pop_back();
    if (u.empty()) u = DEFAULT_API_BASE;
    return u;
}
static void save_config() {
    try {
        json j; j["model"]=G.model; j["temperature"]=G.temperature; j["max_tokens"]=G.max_tokens;
        j["autorun"]=G.autorun; j["history_enabled"]=G.history_enabled; j["nores"]=G.nores;
        j["compact_mode"]=G.compact_mode;
        j["fire"]=G.fire;
        j["fire_level"]=G.fire_level;
        j["time_prefix"]=G.time_prefix;
        j["view_sc"]=G.view_sc;
        j["think"]=G.think;
        j["debug_raw"]=G.debug_raw;
        j["reasoning_effort"]=G.reasoning_effort;
        j["stop_sequences"]=G.stop_sequences;
        j["voice_in"]=G.voice_in; j["voice_out"]=G.voice_out;
        j["voice_lang"]=G.voice_lang; j["voice_region"]=G.voice_region;
        j["voice_variant"]=G.voice_variant; j["voice_engine"]=G.voice_engine;
        j["voice_stream"]=G.voice_stream; j["voice_pitch"]=G.voice_pitch;
        j["voice_rate"]=G.voice_rate; j["voice_short"]=G.voice_short;
        j["api_base"]=G.api_base;
        j["aliases"]=G.aliases;
        j["session_name"]=G.session_name;
        j["subagent_max_depth"]=G.sub_max_depth;
        j["subagent_max_running"]=G.sub_max_running;
        j["subagent_max_steps"]=G.sub_max_steps;
        j["subagent_keep_days"]=G.sub_keep_days;
        j["bash_chain_max"]=G.max_bash_chain;
        atomic_write_file(CONFIG_FILE, j.dump(2));
    } catch (const std::exception& e) {
        std::cerr << C_YELLOW << "[config: не удалось сохранить: " << e.what()
                  << "]" << C_RESET << std::endl;
    }
}
static std::vector<std::string> default_stop_sequences() {
    // 23.12.2026: модель иногда генерирует служебные tool-call токены — источник
    // мусора в хвостах строк. Стоп-последовательности обрывают генерацию ДО их
    // появления (проверено: API режет ответ на маркере). Это лечение причины.
    return {
        "\x3c\x7c\x44\x53\x4d\x4c\x7c\x3e",
        "\xef\xbd\x9c\x44\x53\x4d\x4c",
        "</br>"
    };
}

static void load_config() {
    std::ifstream f(CONFIG_FILE);
    if (!f.is_open()) return;
    try {
        std::string c((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        if (c.empty()) return;
        json j = json::parse(c);
        if (j.count("model"))       G.model       = j["model"];
        if (j.count("temperature")) G.temperature = j["temperature"];
        if (j.count("max_tokens"))  G.max_tokens  = j["max_tokens"];
        if (j.count("autorun"))     G.autorun     = j["autorun"];
        if (j.count("history_enabled")) G.history_enabled = j["history_enabled"];
        if (j.count("nores"))       G.nores       = j["nores"];
        if (j.count("debug_raw"))   G.debug_raw   = j["debug_raw"];
        if(j.count("compact_mode")) G.compact_mode=j["compact_mode"];
        if(j.count("fire")) G.fire=j["fire"];
        if(j.count("fire_level") && j["fire_level"].is_number_integer()) {
            G.fire_level = j["fire_level"].get<int>();
            if (G.fire_level < 0) G.fire_level = 0;
            if (G.fire_level > 5) G.fire_level = 5;
        }
        if(j.count("time_prefix")) G.time_prefix=j["time_prefix"];
        if(j.count("view_sc")) G.view_sc=j["view_sc"];
        if(j.count("think")) G.think=j["think"];
        if(j.count("reasoning_effort") && j["reasoning_effort"].is_string())
            G.reasoning_effort = j["reasoning_effort"].get<std::string>();
        if(j.count("stop_sequences") && j["stop_sequences"].is_array()) {
            G.stop_sequences.clear();
            for (auto &sv : j["stop_sequences"]) if (sv.is_string()) G.stop_sequences.push_back(sv.get<std::string>());
        }
        if(j.count("voice_in")) G.voice_in=j["voice_in"];
        if(j.count("voice_out")) G.voice_out=j["voice_out"];
        if(j.count("voice_lang")    && j["voice_lang"].is_string())    G.voice_lang=j["voice_lang"];
        if(j.count("voice_region")  && j["voice_region"].is_string())  G.voice_region=j["voice_region"];
        if(j.count("voice_variant") && j["voice_variant"].is_string()) G.voice_variant=j["voice_variant"];
        if(j.count("voice_engine")  && j["voice_engine"].is_string())  G.voice_engine=j["voice_engine"];
        if(j.count("voice_stream")  && j["voice_stream"].is_string())  G.voice_stream=j["voice_stream"];
        if(j.count("voice_pitch"))  G.voice_pitch=j["voice_pitch"];
        if(j.count("voice_rate"))   G.voice_rate=j["voice_rate"];
        if(j.count("voice_short"))  G.voice_short=j["voice_short"];
        if(j.count("api_base") && j["api_base"].is_string())
            G.api_base = normalize_api_base(j["api_base"].get<std::string>());
        if(j.count("aliases")) G.aliases=j["aliases"].get<std::unordered_map<std::string,std::string>>();
        if(j.count("session_name") && j["session_name"].is_string())
            G.session_name = j["session_name"].get<std::string>();
        if(j.count("subagent_max_depth") && j["subagent_max_depth"].is_number_integer()) {
            G.sub_max_depth = j["subagent_max_depth"].get<int>();
            if (G.sub_max_depth < 0) G.sub_max_depth = 0;
            if (G.sub_max_depth > 3) G.sub_max_depth = 3;
        }
        if(j.count("subagent_max_running") && j["subagent_max_running"].is_number_integer()) {
            G.sub_max_running = j["subagent_max_running"].get<int>();
            if (G.sub_max_running < 1) G.sub_max_running = 1;
            if (G.sub_max_running > 10) G.sub_max_running = 10;
        }
        if(j.count("subagent_max_steps") && j["subagent_max_steps"].is_number_integer()) {
            G.sub_max_steps = j["subagent_max_steps"].get<int>();
            if (G.sub_max_steps < 1) G.sub_max_steps = 1;
            if (G.sub_max_steps > 100) G.sub_max_steps = 100;
        }
        if(j.count("subagent_keep_days") && j["subagent_keep_days"].is_number_integer()) {
            G.sub_keep_days = j["subagent_keep_days"].get<int>();
            if (G.sub_keep_days < 0) G.sub_keep_days = 0;
            if (G.sub_keep_days > 365) G.sub_keep_days = 365;
        }
        if(j.count("bash_chain_max") && j["bash_chain_max"].is_number_integer()) {
            G.max_bash_chain = j["bash_chain_max"].get<int>();
            if (G.max_bash_chain < 1) G.max_bash_chain = 1;
            if (G.max_bash_chain > 200) G.max_bash_chain = 200;
        }
    } catch (const std::exception& e) {
        // Тихая потеря конфига — раньше пользователь не узнавал о поломке.
        std::cerr << C_YELLOW << "[config: не удалось прочитать " << CONFIG_FILE
                  << ": " << e.what() << " — используются дефолты]" << C_RESET << std::endl;
    }
}
static void switch_session(const std::string& name) {
    if (G.history_enabled) save_history(true);
    g_undo_stack.clear();   // undo не должен пересекать границу сессии
    G.session_name = name;
    HISTORY_FILE = SESSIONS_DIR + "/" + name + ".json";
    G.history_file = HISTORY_FILE;
    G.messages.clear();
    G.total_prompt_tokens = 0;
    G.total_completion_tokens = 0;
    G.messages.push_back({{"role","system"},{"content",G.sys_prompt}});
    load_history();
    std::cout << C_GREEN << "[Сессия: " << name << "]" << C_RESET << std::endl;
}
static void rename_session(const std::string& new_name) {
    if (new_name.empty()) {
        std::cerr << C_RED << "[Использование: /rename <новое_имя>]" << C_RESET << std::endl;
        return;
    }
    if (new_name.find('/') != std::string::npos ||
        new_name.find('\\') != std::string::npos) {
        std::cerr << C_RED << "[Недопустимое имя сессии]" << C_RESET << std::endl;
        return;
    }
    if (G.history_enabled) save_history(true);
    std::string old_path = SESSIONS_DIR + "/" + G.session_name + ".json";
    std::string new_path = SESSIONS_DIR + "/" + new_name + ".json";
    std::rename(old_path.c_str(), new_path.c_str()); // ок если старого файла нет
    G.session_name = new_name;
    HISTORY_FILE = new_path;
    G.history_file = new_path;
    std::cout << C_GREEN << "[Сессия переименована: " << new_name << "]" << C_RESET << std::endl;
}

static void list_sessions() {
    DIR* dir = opendir(SESSIONS_DIR.c_str());
    if(!dir) { std::cout << C_GRAY << "[Нет сессий]" << C_RESET << std::endl; return; }
    std::cout << C_YELLOW << "[Сессии]:" << C_RESET << std::endl;
    struct dirent* ent; while((ent=readdir(dir))) {
        std::string fn=ent->d_name;
        if(fn.size()>5 && fn.substr(fn.size()-5)==".json") {
            std::string s=fn.substr(0,fn.size()-5);
            std::cout << (s==G.session_name?C_GREEN "► ":"  ") << s << C_RESET << std::endl;
        }
    } closedir(dir);
}
static std::string expand_aliases(const std::string& input) {
    if(input.empty()||(input[0]!='!'&&input[0]!='/')) return input;
    std::string key=input.substr(1); size_t sp=key.find(' ');
    std::string alias=(sp!=std::string::npos)?key.substr(0,sp):key;
    if(G.aliases.count(alias)) {
        std::string val=G.aliases[alias];
        return (sp!=std::string::npos)?val+key.substr(sp):val;
    } return input;
}
static void search_history(const std::string& query) {
    std::string q=query;
    std::transform(q.begin(),q.end(),q.begin(),
                   [](unsigned char c){ return static_cast<char>(std::tolower(c)); });
    bool found=false;
    for(size_t i=0;i<G.messages.size();++i) {
        std::string role = G.messages[i].value("role", std::string(""));
        if (!G.messages[i].count("content") || !G.messages[i]["content"].is_string()) continue;
        std::string cont = G.messages[i]["content"].get<std::string>();
        std::string low=cont;
        std::transform(low.begin(),low.end(),low.begin(),
                       [](unsigned char c){ return static_cast<char>(std::tolower(c)); });
        if(low.find(q)!=std::string::npos) {
            if(cont.size()>150) cont=cont.substr(0,150)+"...";
            std::cout << C_CYAN << "["<<i<<"] "<<role<<": " << C_RESET << cont << std::endl; found=true;
        }
    } if(!found) std::cout << C_GRAY << "[Ничего не найдено]" << C_RESET << std::endl;
}
static std::string strip_ansi(const std::string& s) {
    std::string out; out.reserve(s.size()); size_t i=0;
    while(i<s.size()) {
        if(s[i]=='\033'){++i;if(i<s.size()&&s[i]=='['){++i;while(i<s.size()&&!((s[i]>='@'&&s[i]<='~')))++i;if(i<s.size())++i;}else if(i<s.size())++i;continue;}
        out+=s[i++];
    } return out;
}
static void export_dialog(const std::string& arg) {
    // По умолчанию пишем в ~/tmp/ (а не в CWD). Явно указанный путь — как задан.
    std::string def_dir = get_home_dir() + "/tmp/";
    std::string fmt="md";
    std::string file;
    size_t sp=arg.find(' ');
    if(sp!=std::string::npos){fmt=arg.substr(0,sp);file=arg.substr(sp+1);}
    else if(!arg.empty()){fmt=arg;}
    if(file.empty()) file = def_dir + "dialog_export." + fmt;
    else if(file[0]=='~') file = get_home_dir() + file.substr(1);
    std::ofstream f(file); if(!f.is_open()){std::cerr<<C_RED<<"[Не удалось создать файл: "<<file<<"]"<<C_RESET<<std::endl;return;}
    if (fmt == "json") {
        json arr = json::array();
        for (auto& m : G.messages) arr.push_back(m);
        f << arr.dump(2, ' ', false, json::error_handler_t::replace);
    } else {
        for (auto& m : G.messages) {
            std::string role = m.value("role", std::string("unknown"));
            std::string cont;
            if (m.count("content") && m["content"].is_string())
                cont = m["content"].get<std::string>();
            else if (m.count("content"))
                cont = m["content"].dump();
            std::string txt = (fmt == "txt") ? strip_ansi(cont) : cont;
            f << "## " << role << "\n" << txt << "\n\n";
        }
    }
    std::cout << C_GREEN << "[Экспортировано в " << file << "]" << C_RESET << std::endl;
}

static std::string clip_for_summary(const std::string& s, size_t max_len) {
    if (s.size() <= max_len) return s;
    size_t cut = max_len;
    while (cut > 0 && (s[cut] & 0xC0) == 0x80) --cut;
    return s.substr(0, cut) + "...";
}

static std::string clamp_message_content(const std::string& s, size_t max_len = MAX_MSG_CHARS) {
    if (s.size() <= max_len) return s;
    size_t cut = max_len;
    while (cut > 0 && (s[cut] & 0xC0) == 0x80) --cut;
    std::string out = s.substr(0, cut);
    out += "\n[...сообщение обрезано, лимит " + std::to_string(max_len) + " байт...]";
    if (!is_compact()) {
        std::cout << C_YELLOW << "[Сообщение обрезано: " << s.size()
                  << " -> " << max_len << " байт]" << C_RESET << std::endl;
    }
    return out;
}

static std::string build_local_summary(const std::vector<json>& msgs, int from, int to) {
    std::string out = "[SUMMARY of trimmed context]\n";
    int n = 0;
    for (int i = from; i < to && i < static_cast<int>(msgs.size()); ++i) {
        if (!msgs[i].count("role") || !msgs[i].count("content")) continue;
        if (!msgs[i]["content"].is_string()) continue;
        std::string role = msgs[i]["role"].get<std::string>();
        if (role == "system") continue;
        std::string cont = msgs[i]["content"].get<std::string>();
        std::string flat;
        flat.reserve(cont.size());
        bool sp = false;
        for (size_t k = 0; k < cont.size(); ++k) {
            char c = cont[k];
            if (c == 10 || c == 13 || c == 9 || c == 32) {
                if (!sp) { flat.push_back(32); sp = true; }
            } else {
                flat.push_back(c);
                sp = false;
            }
        }
        out += "- " + role + ": " + clip_for_summary(flat, 600) + "\n";
        if (++n >= 60) {
            out += "- ...\n";
            break;
        }
    }
    if (n == 0) out += "(no user/assistant messages)\n";
    if (out.size() > 12000) out = clip_for_summary(out, 12000);
    return out;
}

static void smart_trim_context() {
    trim_messages_if_needed();   // сначала — ограничение по количеству сообщений
    const size_t MAX_CHARS = (G.max_tokens > 0 ? G.max_tokens : 4096) * 3;
    size_t total = 0;
    for (auto& m : G.messages) {
        if (m.count("content") && m["content"].is_string())
            total += m["content"].get<std::string>().size();
    }
    if (total <= MAX_CHARS) return;

    int sys_idx = -1;
    for (int i = 0; i < static_cast<int>(G.messages.size()); ++i) {
        if (G.messages[i].count("role") && G.messages[i]["role"] == "system") {
            sys_idx = i; break;
        }
    }

    size_t sys_size = 0;
    if (sys_idx >= 0 && G.messages[sys_idx].count("content") &&
        G.messages[sys_idx]["content"].is_string())
        sys_size = G.messages[sys_idx]["content"].get<std::string>().size();

    const size_t SUMMARY_RESERVE = 14000;
    size_t budget = (MAX_CHARS > sys_size + SUMMARY_RESERVE)
        ? (MAX_CHARS - sys_size - SUMMARY_RESERVE)
        : ((MAX_CHARS > sys_size) ? (MAX_CHARS - sys_size) : 0);

    size_t tail_size = 0;
    int split_idx = static_cast<int>(G.messages.size());
    for (int i = static_cast<int>(G.messages.size()) - 1; i >= 0; --i) {
        if (i == sys_idx) continue;
        size_t len = 0;
        if (G.messages[i].count("content") && G.messages[i]["content"].is_string())
            len = G.messages[i]["content"].get<std::string>().size();
        if (tail_size + len > budget) {
            split_idx = i + 1;
            break;
        }
        tail_size += len;
        split_idx = i;
    }

    // Гарантируем, что хотя бы последнее сообщение останется, даже если оно
    // само превышает бюджет (иначе контекст полностью теряется).
    if (split_idx >= static_cast<int>(G.messages.size()) && !G.messages.empty()) {
        split_idx = static_cast<int>(G.messages.size()) - 1;
    }

    int erase_start = (sys_idx >= 0) ? (sys_idx + 1) : 0;
    // FIX(1.4.83): раньше старый summary ПРОПУСКАЛСЯ (erase_start++), а новый
    // вставлялся следом — блоки копились, и модель видела несколько версий
    // одного прошлого. Теперь прежний summary поглощается: его тело вливается
    // в новый, а сам он стирается вместе с диапазоном. Ровно один summary.
    std::string prev_summary_body;
    if (erase_start < static_cast<int>(G.messages.size()) &&
        G.messages[erase_start].count("role") &&
        G.messages[erase_start]["role"] == "system" &&
        G.messages[erase_start].count("content") &&
        G.messages[erase_start]["content"].is_string()) {
        std::string c = G.messages[erase_start]["content"].get<std::string>();
        const std::string hdr = "[SUMMARY of trimmed context]";
        if (c.rfind(hdr, 0) == 0) {
            prev_summary_body = c.substr(hdr.size());
            while (!prev_summary_body.empty() &&
                   (prev_summary_body.front() == '\n' || prev_summary_body.front() == ' '))
                prev_summary_body.erase(prev_summary_body.begin());
        }
    }

    if (split_idx > erase_start) {
        std::string summary = build_local_summary(G.messages, erase_start, split_idx);
        if (!prev_summary_body.empty()) {
            const std::string hdr = "[SUMMARY of trimmed context]\n";
            std::string body = summary;
            if (body.rfind(hdr, 0) == 0) body = body.substr(hdr.size());
            std::string merged = hdr + prev_summary_body + body;
            if (merged.size() > 12000) merged = clip_for_summary(merged, 12000);
            summary = merged;
        }
        if (!is_compact()) {
            std::cout << C_GRAY << "[Trim: " << erase_start << "-" << (split_idx - 1)
                      << " -> summary " << summary.size() << " bytes]"
                      << (prev_summary_body.empty() ? "" : " (поглощён прежний summary)")
                      << C_RESET << std::endl;
        }
        G.messages.erase(G.messages.begin() + erase_start, G.messages.begin() + split_idx);
        json sum = {{"role", "system"}, {"content", summary}};
        G.messages.insert(G.messages.begin() + erase_start, sum);
    }
    if (!is_compact()) {
        std::cout << C_GRAY << "[Context optimized: " << G.messages.size()
                  << " msgs, budget ~" << MAX_CHARS << " chars]" << C_RESET << std::endl;
    }
}

static char** cmd_completion(const char* text, int start, int end) {
    (void)end;
    rl_attempted_completion_over = 1;
    std::vector<std::string> matches;
    std::string t(text);
    static const std::vector<std::string> cmds = {"/help","/save","/load","/clear","/history","/delete","/retry","/tokens","/context","/model","/models","/apibase","/temp","/maxtokens","/reasoning","/system","/file","/img","/autorun","/nores","/compact","/cost","/balance","/update","/about","/exit","/new","/list","/switch","/rename","/undo","/alias","/search","/export","/info","/dump","/voice","/speak","/listen","/FIRE","/time","/cls","/view_sc","/think","/debug"};
    
    try {
        if (start == 0) {
            for (const auto& c : cmds) if (c.rfind(t, 0) == 0) matches.push_back(c);
        } else if (rl_line_buffer && rl_line_buffer[0] == '/' && std::string(rl_line_buffer).rfind("/model ", 0) == 0) {
            // Проверка доступности моделей
            if (!AVAILABLE_MODELS.empty()) {
                for (const auto& m : AVAILABLE_MODELS) {
                    // to_lower_copy объявлен ниже — локальный lower здесь
                    std::string ml = m, tl = t;
                    for (char& c : ml) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                    for (char& c : tl) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                    if (tl.empty() || ml.find(tl) != std::string::npos) matches.push_back(m);
                    if (matches.size() > 40) break;
                }
            }
        }
    } catch (...) {
        return nullptr;
    }

    if (matches.empty()) return nullptr;
    
    char** res = static_cast<char**>(malloc(sizeof(char*) * (matches.size() + 1)));
    if (!res) return nullptr;
    for (size_t i = 0; i < matches.size(); ++i) res[i] = strdup(matches[i].c_str());
    res[matches.size()] = nullptr;
    return res;
}
// D5: readline history — multiline -> one visual line
static std::string history_oneline(const std::string& s, size_t max_len = RL_HIST_MAX_CHARS) {
    std::string h;
    h.reserve(std::min(s.size() + 8, max_len + 8));
    for (size_t i = 0; i < s.size(); ++i) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c == '\n') {
            h += " / "; // multiline marker in readline history
        } else if (c == '\r') {
            continue;
        } else if (c == '\t') {
            h += ' ';
        } else {
            h += static_cast<char>(c);
        }
        if (h.size() >= max_len) {
            h += "...";
            break;
        }
    }
    return h;
}

// E5: rough token estimate (chars/4 + per-message overhead)
static size_t approx_tokens_messages() {
    size_t chars = 0;
    size_t msgs = 0;
    for (auto& m : G.messages) {
        ++msgs;
        if (m.count("content") && m["content"].is_string())
            chars += m["content"].get<std::string>().size();
        else if (m.count("content"))
            chars += m["content"].dump().size();
    }
    return chars / 4 + msgs * 6;
}

static size_t approx_context_chars() {
    size_t chars = 0;
    for (auto& m : G.messages) {
        if (m.count("content") && m["content"].is_string())
            chars += m["content"].get<std::string>().size();
    }
    return chars;
}

static std::string to_lower_copy(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c){ return static_cast<char>(std::tolower(c)); });
    return s;
}

// C3/D4: filter + paginate models list
// a-b/c_d -> "a b c d" чтобы /models claude sonnet находил id с дефисами
static std::string model_id_search_key(const std::string& id) {
    std::string o;
    o.reserve(id.size() + 8);
    for (unsigned char c : id) {
        char ch = static_cast<char>(std::tolower(c));
        if (ch == '-' || ch == '_' || ch == '/' || ch == '.' || ch == ':') o.push_back(' ');
        else o.push_back(ch);
    }
    return o;
}

// Пусто = все. Несколько слов = AND. В токене a|b|c = OR.
static std::vector<std::string> filter_models(const std::string& filt) {
    if (filt.empty()) return AVAILABLE_MODELS;
    std::vector<std::string> tokens;
    {
        std::istringstream ss(filt);
        std::string t;
        while (ss >> t) {
            std::string tl = to_lower_copy(t);
            if (!tl.empty()) tokens.push_back(tl);
        }
    }
    if (tokens.empty()) return AVAILABLE_MODELS;

    std::vector<std::string> out;
    out.reserve(AVAILABLE_MODELS.size() / 4 + 8);
    for (auto& m : AVAILABLE_MODELS) {
        std::string ml = to_lower_copy(m);
        std::string mk = model_id_search_key(m);
        bool ok = true;
        for (auto& tok : tokens) {
            bool any = false;
            if (tok.find('|') != std::string::npos) {
                size_t start = 0;
                while (start <= tok.size()) {
                    size_t bar = tok.find('|', start);
                    std::string alt = (bar == std::string::npos)
                        ? tok.substr(start)
                        : tok.substr(start, bar - start);
                    start = (bar == std::string::npos) ? tok.size() + 1 : bar + 1;
                    if (alt.empty()) continue;
                    if (ml.find(alt) != std::string::npos || mk.find(alt) != std::string::npos) {
                        any = true;
                        break;
                    }
                }
            } else {
                any = (ml.find(tok) != std::string::npos || mk.find(tok) != std::string::npos);
            }
            if (!any) { ok = false; break; }
        }
        if (ok) out.push_back(m);
    }
    return out;
}

// /model arg: exact | N из LAST_MODEL_VIEW | unique filter
// return: 1 ok, 0 fail, 2 ambiguous (LAST_MODEL_VIEW filled)
static int resolve_model_arg(const std::string& arg, std::string& resolved, std::string& err) {
    resolved.clear(); err.clear();
    if (arg.empty()) { err = "пусто"; return -1; }
    for (auto& m : AVAILABLE_MODELS)
        if (m == arg) { resolved = m; return 1; }
    try {
        size_t pos = 0;
        int idx = std::stoi(arg, &pos);
        if (pos == arg.size() && idx >= 1) {
            const auto& view = !LAST_MODEL_VIEW.empty() ? LAST_MODEL_VIEW : AVAILABLE_MODELS;
            if (idx <= static_cast<int>(view.size())) {
                resolved = view[idx - 1];
                return 1;
            }
            err = "номер вне списка (1.." + std::to_string(view.size()) + ")";
            return 0;
        }
    } catch (...) {}
    std::string al = to_lower_copy(arg);
    for (auto& m : AVAILABLE_MODELS)
        if (to_lower_copy(m) == al) { resolved = m; return 1; }
    auto hits = filter_models(arg);
    if (hits.size() == 1) { resolved = hits[0]; return 1; }
    if (hits.empty()) {
        std::vector<std::string> pref;
        for (auto& m : AVAILABLE_MODELS)
            if (to_lower_copy(m).rfind(al, 0) == 0) pref.push_back(m);
        if (pref.size() == 1) { resolved = pref[0]; return 1; }
        if (pref.empty()) { err = "не найдено: " + arg; return 0; }
        LAST_MODEL_VIEW = pref;
        err = "несколько совпадений (" + std::to_string(pref.size()) + "), уточните";
        return 2;
    }
    LAST_MODEL_VIEW = hits;
    err = "несколько совпадений (" + std::to_string(hits.size()) + "), уточните номер или фильтр";
    return 2;
}

// Индикатор заполнения контекста: цветной бар [██████░░░░] NN% + число сообщений.
// Возвращает готовую строку-промпт с \001..\002 (невидимая для readline разметка).
static std::string build_prompt() {
    // compact: minimal prompt, no context bar / hints
    if (is_compact()) {
        std::string pfx = "\001\033[32m\002\xe2\x9d\xaf \001" C_INPUT "\002";
        return pfx;
    }

    size_t chars = 0;
    int msgs = 0;
    for (auto& m : G.messages) {
        if (m.count("content") && m["content"].is_string())
            chars += m["content"].get<std::string>().size();
        ++msgs;
    }
    size_t limit = static_cast<size_t>((G.max_tokens > 0 ? G.max_tokens : 4096)) * 3;
    int pct = static_cast<int>(std::min<size_t>(100, (chars * 100) / (limit > 0 ? limit : 1)));

    // Цвет по заполнению: зелёный < 50 < жёлтый < 80 < красный
    const char* col = (pct < 50) ? "\033[32m" : (pct < 80) ? "\033[33m" : "\033[31m";

    const int W = 10;
    int filled = (pct * W + 50) / 100;          // округление
    std::string bar;
    for (int i = 0; i < W; ++i)
        bar += (i < filled) ? "\xe2\x96\x88"   // █ full block
                            : "\xe2\x96\x91";   // ░ light shade

    // \001..\002 — обёртки невидимых символов для корректного подсчёта длины readline
    char pct_s[8]; snprintf(pct_s, sizeof(pct_s), "%d", pct);
    std::string p;
    p += "\n";
    p += "\001"; p += C_GRAY;   p += "\002"; p += "\xe2\x94\x82 ";          // │
    p += "\001"; p += col;      p += "\002"; p += bar;
    p += "\001"; p += C_GRAY;   p += "\002"; p += " " + std::string(pct_s) + "%";
    p += " \xc2\xb7 " + std::to_string(msgs) + " msg";
    p += " \xc2\xb7 ~" + std::to_string(approx_tokens_messages()) + " tok";
    p += "\001"; p += C_RESET;  p += "\002"; p += "\n";
    p += "\001"; p += C_BOLD;   p += C_GREEN; p += "\002"; p += "\xe2\x9d\xaf "; // ❯
    p += "\001"; p += C_INPUT;  p += "\002";
    return p;
}

// Дата-время по Москве (UTC+3, без перехода на летнее время с 2014).
static std::string moscow_now_str() {
    std::time_t t = std::time(nullptr);
    std::time_t m = t + 3 * 3600;
    std::tm msk{};
    gmtime_r(&m, &msk);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%02d.%02d.%04d %02d:%02d:%02d",
                  msk.tm_mday, msk.tm_mon + 1, msk.tm_year + 1900,
                  msk.tm_hour, msk.tm_min, msk.tm_sec);
    return std::string(buf);
}

// Профиль OpenAI-совместимого маршрута 302.ai.
// Поля у разных провайдеров не взаимозаменяемы: Claude и часть reasoning-моделей
// отклоняют temperature, а разные маршруты имеют разные лимиты max_tokens.
enum class ModelProtocol { OpenAI, Anthropic };

struct ModelRouteProfile {
    ModelProtocol protocol = ModelProtocol::OpenAI;
    bool send_temperature = true;
    bool supports_reasoning_effort = false;
    bool supports_effort_max = false;
    bool omit_max_tokens = false;
    int max_output_tokens = 300000;
};

static ModelRouteProfile model_route_profile(const std::string& model) {
    ModelRouteProfile p;
    const std::string m = to_lower_copy(model);

    // Anthropic-совместимые маршруты 302.ai.
    if (m.find("claude-") != std::string::npos) {
        p.protocol = ModelProtocol::Anthropic;
        p.send_temperature = (m != "sale/claude-opus-5-5");
        p.max_output_tokens = 65536;
        return p;
    }

    // sale/kimi-k3.1-pro принимает только базовый payload: без temperature,
    // max_tokens и reasoning_effort. Обычный kimi-k3.1-pro устроен иначе.
    if (m == "sale/kimi-k3.1-pro") {
        p.send_temperature = false;
        p.omit_max_tokens = true;
        return p;
    }
    if (m == "kimi-k3.1-pro") {
        p.send_temperature = false;
        p.max_output_tokens = 131072;
        p.supports_reasoning_effort = true;
        p.supports_effort_max = true;
        return p;
    }

    // Kimi K3 и sale/kimi-k3 принимают все основные поля.
    if (m.find("kimi-k3") != std::string::npos) {
        p.supports_reasoning_effort = true;
        p.supports_effort_max = true;
        return p;
    }

    // Kimi K2 reasoning-маршруты не принимают temperature.
    if (m.find("kimi-k2") != std::string::npos) {
        p.send_temperature = false;
        p.supports_reasoning_effort = true;
        return p;
    }

    // Terra — исключение среди GPT-6: принимает temperature и большой output.
    if (m == "gpt-6.1-terra") {
        p.supports_reasoning_effort = true;
        p.supports_effort_max = true;
        return p;
    }

    // Остальные GPT-6.x reasoning-маршруты: без temperature, output <= 64K.
    if (m.find("gpt-6") != std::string::npos) {
        p.send_temperature = false;
        p.max_output_tokens = 65536;
        p.supports_reasoning_effort = true;
        return p;
    }

    // GPT-5.6: без temperature, output <= 64K.
    if (m.find("gpt-5.6") != std::string::npos) {
        p.send_temperature = false;
        p.max_output_tokens = 65536;
        p.supports_reasoning_effort = true;
        return p;
    }

    // Компактные GPT-5.4 reasoning-модели.
    if (m.find("gpt-5.4-mini") != std::string::npos ||
        m.find("gpt-5.4-nano") != std::string::npos) {
        p.send_temperature = false;
        p.max_output_tokens = 131072;
        p.supports_reasoning_effort = true;
        return p;
    }

    // DeepSeek V4.1 reasoning-маршруты (302.ai). Проверено 08.11.2026:
    // reasoning_effort принимается, max даёт втрое-вчетверо больше reasoning-токенов.
    if (m.find("deepseek") != std::string::npos) {
        p.supports_reasoning_effort = true;
        p.supports_effort_max = true;
        return p;
    }

    return p;
}

static bool reasoning_effort_supported(const ModelRouteProfile& p,
                                       const std::string& effort) {
    if (!p.supports_reasoning_effort || effort.empty()) return false;
    if (effort == "low" || effort == "medium" || effort == "high" ||
        effort == "xhigh")
        return true;
    return effort == "max" && p.supports_effort_max;
}

static int effective_max_tokens(const std::string& model) {
    const ModelRouteProfile p = model_route_profile(model);
    int mt = G.max_tokens;
    if (p.max_output_tokens > 0 && mt > p.max_output_tokens)
        mt = p.max_output_tokens;
    return mt;
}


// ───────────────────── Картинки (/img, маркер [IMG: путь]) ─────────────────
static std::string b64_encode(const std::string& in) {
    static const char* T = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((in.size() + 2) / 3) * 4);
    size_t i = 0;
    while (i + 2 < in.size()) {
        unsigned v = (static_cast<unsigned char>(in[i]) << 16) |
                     (static_cast<unsigned char>(in[i+1]) << 8) |
                     static_cast<unsigned char>(in[i+2]);
        out += T[(v >> 18) & 63]; out += T[(v >> 12) & 63];
        out += T[(v >> 6) & 63];  out += T[v & 63];
        i += 3;
    }
    if (i < in.size()) {
        unsigned v = static_cast<unsigned char>(in[i]) << 16;
        if (i + 1 < in.size()) v |= static_cast<unsigned char>(in[i+1]) << 8;
        out += T[(v >> 18) & 63]; out += T[(v >> 12) & 63];
        out += (i + 1 < in.size()) ? T[(v >> 6) & 63] : '=';
        out += '=';
    }
    return out;
}

static std::string detect_image_mime(const std::string& data) {
    auto b = [&](size_t i) -> unsigned char { return i < data.size() ? static_cast<unsigned char>(data[i]) : 0; };
    if (data.size() >= 3 && b(0)==0xFF && b(1)==0xD8) return "image/jpeg";
    if (data.size() >= 8 && b(0)==0x89 && b(1)==0x50 && b(2)==0x4E && b(3)==0x47) return "image/png";
    if (data.size() >= 6 && data.compare(0,4,"GIF8")==0) return "image/gif";
    if (data.size() >= 12 && data.compare(0,4,"RIFF")==0 && data.compare(8,4,"WEBP")==0) return "image/webp";
    if (data.size() >= 2 && b(0)=='B' && b(1)=='M') return "image/bmp";
    return "";
}

static bool read_file_bytes(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) return false;
    out.assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return true;
}

// Путь → data URL для API. Большие/не-JPEG/PNG сжимаются через ffmpeg.
static std::string image_to_data_url(const std::string& path_in, std::string* err_out = nullptr) {
    std::string path = path_in;
    if (!path.empty() && path[0] == '~') path = get_home_dir() + path.substr(1);
    struct stat st{};
    if (stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
        if (err_out) *err_out = "файл не найден: " + path;
        return "";
    }
    static std::mutex img_cache_mu;
    static std::unordered_map<std::string,std::string> img_cache;
    const std::string cache_key = path + "|" + std::to_string((long long)st.st_mtime) +
                                  "|" + std::to_string((long long)st.st_size);
    {
        std::lock_guard<std::mutex> lk(img_cache_mu);
        auto it = img_cache.find(cache_key);
        if (it != img_cache.end()) return it->second;
    }
    std::string raw;
    if (!read_file_bytes(path, raw) || raw.empty()) {
        if (err_out) *err_out = "не удалось прочитать: " + path;
        return "";
    }
    std::string mime = detect_image_mime(raw);
    if (mime.empty()) {
        if (err_out) *err_out = "не картинка (по сигнатуре): " + path;
        return "";
    }
    bool need_convert = (mime != "image/jpeg" && mime != "image/png") ||
                        raw.size() > static_cast<size_t>(MAX_IMG_BYTES);
    if (!need_convert && raw.size() > 200000) {
        std::string probe = "ffprobe -v error -select_streams v:0 -show_entries stream=width,height -of csv=p=0:nk=1 "
                            + shell_escape(path) + " 2>/dev/null";
        FILE* fp = popen(probe.c_str(), "r");
        if (fp) {
            char buf[128] = {0};
            if (fgets(buf, sizeof buf, fp)) {
                int w = 0, h = 0;
                if (sscanf(buf, "%d,%d", &w, &h) == 2 &&
                    (w > IMG_MAXSIDE || h > IMG_MAXSIDE)) need_convert = true;
            }
            pclose(fp);
        }
    }
    if (need_convert) {
        std::string tmp_path = get_home_dir() + "/tmp/.swimg_" + std::to_string(getpid()) + "_" +
                               std::to_string(static_cast<long>(time(nullptr))) + ".jpg";
        std::string cmd = "ffmpeg -y -v error -i " + shell_escape(path) +
                          " -vf \"scale='min(" + std::to_string(IMG_MAXSIDE) + ",iw)':'min(" +
                          std::to_string(IMG_MAXSIDE) + ",ih)':force_original_aspect_ratio=decrease\" -q:v 4 " +
                          shell_escape(tmp_path) + " 2>/dev/null";
        FILE* fp = popen(cmd.c_str(), "r");
        int rc = fp ? pclose(fp) : -1;
        std::string conv;
        if (rc == 0 && read_file_bytes(tmp_path, conv) && !conv.empty()) {
            raw = conv; mime = "image/jpeg";
        } else {
            std::remove(tmp_path.c_str());
            if (err_out) *err_out = "ffmpeg не смог сжать: " + path;
            return "";
        }
        std::remove(tmp_path.c_str());
    }
    std::string _url = "data:" + mime + ";base64," + b64_encode(raw);
    {
        std::lock_guard<std::mutex> lk(img_cache_mu);
        if (img_cache.size() > 32) img_cache.clear();
        img_cache[cache_key] = _url;
    }
    return _url;
}

// Находит в тексте маркеры [IMG: путь] (так картинку можно приложить из bash-вывода).
static void extract_img_markers(const std::string& text, std::vector<std::string>& out) {
    size_t pos = 0;
    while ((pos = text.find("[IMG:", pos)) != std::string::npos) {
        size_t e = text.find("]", pos + 5);
        if (e == std::string::npos) break;
        std::string p = text.substr(pos + 5, e - pos - 5);
        while (!p.empty() && (p.front()==' '||p.front()=='\t')) p.erase(0,1);
        while (!p.empty() && (p.back()==' '||p.back()=='\t'||p.back()=='\r'||p.back()=='\n')) p.pop_back();
        if (!p.empty()) out.push_back(p);
        pos = e + 1;
    }
}

// Собирает messages для OpenAI-совместимого API: сообщения с полем "images"
// превращаются в content-массив [text, image_url...].
static json build_openai_messages(const json& messages_out) {
    json arr = json::array();
    for (const auto& m : messages_out) {
        bool has_imgs = m.contains("images") && m["images"].is_array() && !m["images"].empty();
        if (!has_imgs) { arr.push_back(m); continue; }
        std::string text;
        if (m.contains("content") && m["content"].is_string())
            text = m["content"].get<std::string>();
        json parts = json::array();
        parts.push_back({{"type","text"},{"text",text}});
        for (const auto& pv : m["images"]) {
            std::string p = pv.is_string() ? pv.get<std::string>() : std::string();
            std::string err;
            std::string url = image_to_data_url(p, &err);
            if (!url.empty())
                parts.push_back({{"type","image_url"},{"image_url",{{"url",url}}}});
            else
                parts.push_back({{"type","text"},{"text","[картинка недоступна: " + p +
                                 (err.empty() ? "" : " (" + err + ")") + "]"}});
        }
        json nm;
        nm["role"] = m.value("role", std::string("user"));
        nm["content"] = parts;
        arr.push_back(nm);
    }
    return arr;
}

static json make_model_request(const std::string& model,
                               const json& messages_out) {
    const ModelRouteProfile p = model_route_profile(model);
    json j;
    j["model"] = model;

    if (p.protocol == ModelProtocol::Anthropic) {
        // Anthropic Messages API не принимает system как отдельное сообщение.
        // Системные сообщения передаются полем system, max_tokens обязателен.
        std::string system_text;
        json native_messages = json::array();
        for (const auto& m : messages_out) {
            const std::string role = m.value("role", std::string());
            std::string content;
            if (m.contains("content") && m["content"].is_string())
                content = m["content"].get<std::string>();
            else if (m.contains("content"))
                content = m["content"].dump();
            if (role == "system") {
                if (!system_text.empty()) system_text += "\n\n";
                system_text += content;
            } else if (role == "user" || role == "assistant") {
                if (!native_messages.empty() &&
                    native_messages.back().value("role", "") == role) {
                    std::string previous =
                        native_messages.back().value("content", "");
                    native_messages.back()["content"] =
                        previous + "\n\n" + content;
                } else {
                    native_messages.push_back({
                        {"role", role},
                        {"content", content}
                    });
                }
            }
        }
        if (!system_text.empty()) j["system"] = system_text;
        j["messages"] = native_messages;
        j["max_tokens"] = effective_max_tokens(model);
        if (p.send_temperature)
            j["temperature"] = G.temperature;
        if (reasoning_effort_supported(p, G.reasoning_effort))
            j["reasoning_effort"] = G.reasoning_effort;
        if (!G.stop_sequences.empty()) j["stop_sequences"] = G.stop_sequences;
        return j;
    }

    j["messages"] = build_openai_messages(messages_out);
    if (p.send_temperature)
        j["temperature"] = G.temperature;
    if (!p.omit_max_tokens)
        j["max_tokens"] = effective_max_tokens(model);
    if (reasoning_effort_supported(p, G.reasoning_effort))
        j["reasoning_effort"] = G.reasoning_effort;
    if (!G.stop_sequences.empty()) j["stop"] = G.stop_sequences;
    return j;
}

// 302.ai маскирует несовместимые параметры как HTTP 400/401/404 с err_code=-10003.
// Последовательно пробуем более консервативные формы payload.
static json compatible_model_request(json j, int stage,
                                     ModelProtocol protocol) {
    j.erase("temperature");
    j.erase("reasoning_effort");
    j.erase("stop");
    j.erase("stop_sequences");
    if (protocol == ModelProtocol::Anthropic) {
        // У части старых Claude-маршрутов лимит ответа ниже общего. После -10003
        // последовательно уменьшаем output: 32K, 16K, 8K, 4K.
        static const int anthropic_limits[] = {32768, 16384, 8192, 4096};
        if (stage >= 0 && stage < 4) {
            if (j.contains("max_tokens") && j["max_tokens"].is_number_integer() &&
                j["max_tokens"].get<int>() > anthropic_limits[stage])
                j["max_tokens"] = anthropic_limits[stage];
        }
        return j;
    }
    if (stage == 0) {
        if (j.contains("max_tokens") && j["max_tokens"].is_number_integer() &&
            j["max_tokens"].get<int>() > 65536)
            j["max_tokens"] = 65536;
    } else if (stage == 1) {
        j.erase("max_tokens");
    } else if (stage == 2) {
        int mt = 65536;
        if (j.contains("max_tokens") && j["max_tokens"].is_number_integer())
            mt = j["max_tokens"].get<int>();
        if (mt > 65536) mt = 65536;
        j.erase("max_tokens");
        j["max_completion_tokens"] = mt;
    } else {
        j.erase("max_tokens");
        j.erase("max_completion_tokens");
    }
    return j;
}

// ── Сборка запроса отдельно от отправки (шаг 3 по ~/tmp/OC.txt) ──
// Смысл: то, что уходит в сеть, можно собрать и проверить без сети.
// build_request_payload — тело из модели и сообщений; build_api_request — URL,
// заголовки и сериализованное тело. Отправка остаётся в do_api_request.
struct ApiRequestPlan {
    std::string url;
    std::vector<std::string> headers;
    std::string body;
    bool anthropic = false;
    bool ok = false;
    std::string error;
};

static std::string build_api_url(const std::string& api_base, bool anthropic) {
    return api_base + (anthropic ? "/v1/messages" : "/v1/chat/completions");
}

static std::vector<std::string> build_api_headers(const std::string& api_key, bool anthropic) {
    std::vector<std::string> hs;
    hs.push_back("Content-Type: application/json");
    if (anthropic) {
        hs.push_back("x-api-key: " + api_key);
        hs.push_back("anthropic-version: 2023-06-01");
    } else {
        hs.push_back("Authorization: Bearer " + api_key);
        // FIX(1.4.91): без этого curl ждёт 100-continue до секунды и сервер
        // успевает ответить 100 и замолчать.
        hs.push_back("Expect:");
    }
    return hs;
}

static ApiRequestPlan build_api_request(const std::string& model,
                                        const json& payload,
                                        const std::string& api_base,
                                        const std::string& api_key) {
    ApiRequestPlan plan;
    if (api_key.empty()) { plan.error = "пустой API-ключ"; return plan; }
    const ModelRouteProfile profile = model_route_profile(model);
    plan.anthropic = (profile.protocol == ModelProtocol::Anthropic);
    plan.url = build_api_url(api_base, plan.anthropic);
    plan.headers = build_api_headers(api_key, plan.anthropic);
    plan.body = payload.dump(-1, ' ', false, json::error_handler_t::replace);
    plan.ok = true;
    return plan;
}

// ── Классификация ошибок API (шаг 2 по ~/tmp/OC.txt, образцы в ~/tmp/sw_chat_fixtures) ──
// Порядок важен: 302.ai кладёт смысл в error.err_code, и статус бывает противоположен ему.
// Пример из образцов: bad_format — ошибка запроса, но HTTP 500 (-10003). Повторять нельзя.
enum class ErrorKind {
    None,
    Auth,          // 401/403, err_code -10002
    NoMoney,       // 402
    BadRequest,    // -10003 (в т.ч. под маской HTTP 500)
    UnknownModel,  // -10026, обычно 404
    RateLimit,     // 429
    ServerBusy,    // 5xx без известного err_code
    GatewayHtml,   // HTML вместо JSON
    OtherHttp,     // прочие не-200
    NetworkDns,    // curl 5, 6
    NetworkConnect,// curl 7
    Timeout,       // curl 28
    NetworkOther   // прочие curl-ошибки
};

static const char* error_kind_name(ErrorKind k) {
    switch (k) {
        case ErrorKind::None:           return "none";
        case ErrorKind::Auth:           return "auth";
        case ErrorKind::NoMoney:        return "no_money";
        case ErrorKind::BadRequest:     return "bad_request";
        case ErrorKind::UnknownModel:   return "unknown_model";
        case ErrorKind::RateLimit:      return "rate_limit";
        case ErrorKind::ServerBusy:     return "server_busy";
        case ErrorKind::GatewayHtml:    return "gateway_html";
        case ErrorKind::OtherHttp:      return "other_http";
        case ErrorKind::NetworkDns:     return "network_dns";
        case ErrorKind::NetworkConnect: return "network_connect";
        case ErrorKind::Timeout:        return "timeout";
        case ErrorKind::NetworkOther:   return "network_other";
    }
    return "unknown";
}

// err_code из тела; 0, если тела нет или оно не разобралось.
static int extract_err_code(const std::string& body) {
    if (body.empty()) return 0;
    json bj = json::parse(body, nullptr, false);
    if (bj.is_discarded() || !bj.is_object()) return 0;
    if (!bj.contains("error") || !bj["error"].is_object()) return 0;
    const json& e = bj["error"];
    if (e.contains("err_code") && e["err_code"].is_number_integer())
        return e["err_code"].get<int>();
    return 0;
}

static bool body_looks_html(const std::string& body) {
    std::string head = body.substr(0, 256);
    for (char& ch : head) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return head.find("<!doctype") != std::string::npos || head.find("<html") != std::string::npos;
}

// curl_code == 0 — ответ получен, смотрим статус и тело.
static ErrorKind classify_error(long http_code, long curl_code, const std::string& body) {
    if (curl_code != 0) {
        switch (curl_code) {
            case 5: case 6: return ErrorKind::NetworkDns;
            case 7:         return ErrorKind::NetworkConnect;
            case 28:        return ErrorKind::Timeout;
            default:        return ErrorKind::NetworkOther;
        }
    }
    if (body_looks_html(body)) return ErrorKind::GatewayHtml;
    const int ec = extract_err_code(body);
    if (ec == -10002) return ErrorKind::Auth;
    if (ec == -10003) return ErrorKind::BadRequest;
    if (ec == -10026) return ErrorKind::UnknownModel;
    if (http_code == 401 || http_code == 403) return ErrorKind::Auth;
    if (http_code == 402) return ErrorKind::NoMoney;
    if (http_code == 429) return ErrorKind::RateLimit;
    if (http_code >= 500 && http_code < 600) return ErrorKind::ServerBusy;
    if (http_code != 200) return ErrorKind::OtherHttp;
    return ErrorKind::None;
}

// Решение о повторе. Опирается на classify_error: 302.ai маскирует ошибку
// запроса под HTTP 500 (err_code -10003), и повторять её нельзя — это жжёт квоту.
// Частичный ответ не повторяем: команды из него уже могли выполниться.
static bool should_retry_request(long http_code, long curl_code,
                                 const std::string& body, bool partial_answer) {
    if (curl_code == CURLE_COULDNT_CONNECT) return true;
    if (curl_code == CURLE_OPERATION_TIMEDOUT && !partial_answer) return true;
    if (http_code == 429 || http_code == 408) return true;
    if (http_code >= 500 && http_code < 600)
        return classify_error(http_code, curl_code, body) != ErrorKind::BadRequest;
    return false;
}

// Что делать при данном виде ошибки. Одна точка правды: и HTTP-ветка,
// и сетевые ошибки, и финальное сообщение берут текст отсюда.
static const char* error_hint(ErrorKind k) {
    switch (k) {
        case ErrorKind::Auth:
            return "Ключ 302.ai отклонён: ~/.config/302_key или 302_API_KEY";
        case ErrorKind::NoMoney:
            return "На счету 302.ai закончились средства: /balance";
        case ErrorKind::BadRequest:
            return "Параметры запроса отклонены: проверьте /model, /temp, /maxtokens и /reasoning";
        case ErrorKind::UnknownModel:
            return "Модель не существует или не поддерживается: /models, затем /model";
        case ErrorKind::RateLimit:
            return "Слишком часто: подождите, повторы уже с паузой";
        case ErrorKind::ServerBusy:
            return "Сервер провайдера перегружен: повторяю, если не помогло — смените модель";
        case ErrorKind::GatewayHtml:
            return "Вместо JSON пришла HTML-страница шлюза: проверьте /apibase и сеть";
        case ErrorKind::NetworkDns:
            return "Не разрешается имя хоста: проверьте сеть и /apibase";
        case ErrorKind::NetworkConnect:
            return "Нет соединения с сервером: проверьте сеть и /apibase";
        case ErrorKind::Timeout:
            return "Сервер не ответил вовремя: повторите позже или смените модель";
        case ErrorKind::OtherHttp:
            return "Неожиданный ответ сервера: см. сырой ответ (/debug on)";
        case ErrorKind::NetworkOther:
            return "Сетевая ошибка: проверьте соединение";
        case ErrorKind::None:
            return "";
    }
    return "";
}

// DUMP-ALL: сырой ответ API пишем при ЛЮБОМ исходе (curl error, не-200,
// прерывание), не только при 200. Иначе рецидив пустого вывода уходит без следа.
static void dump_raw_any(const std::string& body, long http_code, const char* tag,
                          ErrorKind kind = ErrorKind::None) {
    if (!G.debug_raw) return;
    try {
        std::ofstream df(get_home_dir() + "/tmp/api_raw.json");
        if (df.is_open()) {
            df << "{\"_tag\":\"" << tag << "\",\"_http\":" << http_code
               << ",\"_error_kind\":\"" << error_kind_name(kind) << "\""
               << ",\"_body\":";
            json bj = json::parse(body, nullptr, false);
            if (bj.is_discarded()) df << json(body).dump();
            else df << bj.dump();
            df << "}";
            df.close();
        }
    } catch (...) {}
}

// 302.ai подмешивает в content свой блок модерации:
//   <ds_safety>[用户未成年]否 ... [规则]无</ds_safety>Safe
// В терминале без CJK-шрифта он рисуется ромбами, а иногда занимает весь ответ.
// Вырезаем блок целиком и слово Safe сразу за ним; остальное не трогаем.
static std::string strip_ds_safety(const std::string& in) {
    if (in.find("<ds_safety>") == std::string::npos) return in;
    std::string out;
    out.reserve(in.size());
    size_t pos = 0;
    while (pos < in.size()) {
        size_t ts = in.find("<ds_safety>", pos);
        if (ts == std::string::npos) { out.append(in, pos, std::string::npos); break; }
        out.append(in, pos, ts - pos);
        size_t te = in.find("</ds_safety>", ts);
        if (te == std::string::npos) break;              // блок не закрыт — режем до конца
        size_t after = te + 12;                          // длина "</ds_safety>"
        if (in.compare(after, 4, "Safe") == 0) after += 4;
        pos = after;
    }
    // Схлопываем пустоту, оставшуюся от вырезанного блока.
    size_t b = out.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return "";
    size_t e = out.find_last_not_of(" \t\r\n");
    return out.substr(b, e - b + 1);
}

// Маркер тишины: ТОЛЬКО строка-комментарий "# <маркер>" после ведущих пробелов.
// Раньше искали подстроку во всём коде блока: grep по истории с этим словом
// глушил вывод и выглядел как "вывод сломался".
static bool has_nochain_marker(const std::string& code) {
    const std::string mk = "NO" "CHAIN";
    size_t pos = 0;
    while (pos <= code.size()) {
        size_t nl = code.find('\n', pos);
        size_t end = (nl == std::string::npos) ? code.size() : nl;
        size_t b = pos;
        while (b < end && (code[b] == ' ' || code[b] == '\t')) ++b;
        if (b < end && code[b] == '#') {
            ++b;
            while (b < end && (code[b] == ' ' || code[b] == '\t')) ++b;
            if (end - b >= mk.size() && code.compare(b, mk.size(), mk) == 0) {
                size_t after = b + mk.size();
                if (after == end || !(std::isalnum(static_cast<unsigned char>(code[after])) || code[after] == '_'))
                    return true;
            }
        }
        if (nl == std::string::npos) break;
        pos = nl + 1;
    }
    return false;
}

std::string do_api_request(bool &aborted) {
    aborted = false;
    // Отчёты завершённых субагентов этому агенту — как synthetic user-сообщение.
    {
        std::string reports = subagent_collect_reports(g_subagent_self_id);
        if (!reports.empty()) {
            G.messages.push_back({{"role", "user"},
                {"content", clamp_message_content(std::string("[Отчёты фоновых субагентов]:") + reports)}});
        }
    }
    std::string api_key = get_api_key();
    if (api_key.empty()) return "";
    CurlPtr curl_owner(curl_easy_init());
    CURL *curl = curl_owner.get();
    if (!curl) return "";
    smart_trim_context();

    // E5: local estimate after trim
    {
        size_t est = approx_tokens_messages();
        size_t ch = approx_context_chars();
        if (!is_compact() && !G.fire) {
            std::cout << C_GRAY << "[context ~" << est << " tok / " << ch
                      << " chars, max_tokens=" << G.max_tokens << "]" << C_RESET << std::endl;
        }
    }

    // /time on: добавляем дату-время МСК в начало последнего user-сообщения
    // (в КОПИЮ, G.messages и история не меняются; на экран ничего не выводим).
    json messages_out = G.messages;
    if (G.time_prefix && !messages_out.empty()) {
        for (int i = static_cast<int>(messages_out.size()) - 1; i >= 0; --i) {
            if (messages_out[i].value("role", std::string()) == "user") {
                std::string prefix = "[Текущие дата и время (МСК, UTC+3): "
                                     + moscow_now_str() + "]\n";
                messages_out[i]["content"] = prefix +
                    messages_out[i].value("content", std::string());
                break;
            }
        }
    }
    const std::string api_base = normalize_api_base(G.api_base);

    // ВАЖНО: curl_slist_append(head, ...) возвращает ТОТ ЖЕ head.
    // unique_ptr::reset(p) освобождает старое значение через deleter, даже
    // если p совпадает со старым — поэтому нельзя делать reset(append(get())).
    // Правильно: собрать список "голым", затем один раз передать владение.
    SlistPtr headers_owner;
    {
        struct curl_slist* raw =
            curl_slist_append(nullptr, "Content-Type: application/json");
        std::string auth = "Authorization: Bearer " + api_key;
        raw = curl_slist_append(raw, auth.c_str());
        // FIX(1.4.91): без этого curl ждёт 100-continue до секунды и сервер
        // успевает ответить 100 и замолчать.
        raw = curl_slist_append(raw, "Expect:");
        headers_owner.reset(raw);
    }
    struct curl_slist *headers = headers_owner.get();

    SlistPtr anthropic_headers_owner;
    {
        struct curl_slist* raw =
            curl_slist_append(nullptr, "Content-Type: application/json");
        std::string anthropic_auth = "x-api-key: " + api_key;
        raw = curl_slist_append(raw, anthropic_auth.c_str());
        raw = curl_slist_append(raw, "anthropic-version: 2023-06-01");
        anthropic_headers_owner.reset(raw);
    }
    struct curl_slist *anthropic_headers = anthropic_headers_owner.get();

    auto header_cb = [](char* buffer, size_t size, size_t nitems, void* userp) -> size_t {
        size_t total = size * nitems;
        StreamState* st = static_cast<StreamState*>(userp);
        st->note_progress();
        const std::string key = "retry-after:";
        if (total >= key.size()) {
            std::string lower;
            lower.reserve(key.size());
            for (size_t i = 0; i < key.size(); ++i)
                lower += static_cast<char>(std::tolower(static_cast<unsigned char>(buffer[i])));
            if (lower == key) {
                std::string v(buffer + key.size(), total - key.size());
                while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(0, 1);
                while (!v.empty() && (v.back() == '\r' || v.back() == '\n' || v.back() == ' '))
                    v.pop_back();
                try { if (!v.empty()) st->retry_after = std::stoi(v); } catch (...) {}
            }
        }
        return total;
    };

    auto write_cb = [](void *contents, size_t size, size_t nmemb, void *userp) -> size_t {
        if (g_stream_abort) return 0;
        size_t total = size * nmemb;
        StreamState* st = static_cast<StreamState*>(userp);
        st->note_progress();
        if (!st->header_cleared) {
            st->header_cleared = true;
            spinner_stop();
        }
        st->full_content.append(static_cast<char*>(contents), total);
        return total;
    };

    // Auto-fallback: если модель стабильно отдаёт 429/5xx — одна попытка с другой
    static const std::vector<std::string> FALLBACK_MODELS = {
        "deepseek-chat",
        "gpt-5.6-sol",
        "gemini-3.1-pro-preview"
    };

    auto do_attempt = [&](const std::string& model_name, std::string& body_out,
                          long& http_out, CURLcode& curl_out) -> bool {
        StreamState st;
        st.reset();
        const ModelRouteProfile profile = model_route_profile(model_name);
        const json baseLocal = make_model_request(model_name, messages_out);
        json jLocal = baseLocal;
        ApiRequestPlan plan = build_api_request(model_name, jLocal, api_base, api_key);
        if (!plan.ok) {
            http_out = 0; curl_out = CURLE_FAILED_INIT; body_out.clear();
            return false;
        }
        const std::string request_url = plan.url;
        std::string jsonLocal = plan.body;
        struct curl_slist* request_headers = nullptr;
        for (const auto& h : plan.headers)
            request_headers = curl_slist_append(request_headers, h.c_str());
        SlistPtr request_headers_owner(request_headers);
        request_headers = request_headers_owner.get();

        int retries = API_MAX_RETRIES; long backoff = API_RETRY_BACKOFF_S; bool ok = false;
        int compatibility_stage = 0;
        while (retries-- > 0) {
            st.reset();
            curl_easy_setopt(curl, CURLOPT_URL, request_url.c_str());
            curl_easy_setopt(curl, CURLOPT_POSTFIELDS, jsonLocal.c_str());
            curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE, static_cast<long>(jsonLocal.size()));
            curl_easy_setopt(curl, CURLOPT_HTTPHEADER, request_headers);
            curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION,
                             static_cast<size_t(*)(void*,size_t,size_t,void*)>(write_cb));
            curl_easy_setopt(curl, CURLOPT_WRITEDATA, &st);
            curl_easy_setopt(curl, CURLOPT_HEADERFUNCTION,
                             static_cast<size_t(*)(char*,size_t,size_t,void*)>(header_cb));
            curl_easy_setopt(curl, CURLOPT_HEADERDATA, &st);
            curl_easy_setopt(curl, CURLOPT_TIMEOUT, CURL_TOTAL_TIMEOUT_S);
            curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, CURL_CONNECT_TIMEOUT_S);
            // FIX(1.4.91): тишина в сокете дольше CURL_STALL_TIMEOUT_S = обрыв,
            // а не ожидание до общего таймаута.
            curl_easy_setopt(curl, CURLOPT_LOW_SPEED_LIMIT, 1L);
            curl_easy_setopt(curl, CURLOPT_LOW_SPEED_TIME, CURL_STALL_TIMEOUT_S);
            curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
            // Включаем progress-колбэк — он позволяет прервать запрос
            // по Ctrl+C ещё до прихода первых байт ответа.
            curl_easy_setopt(curl, CURLOPT_NOPROGRESS, 0L);
            curl_easy_setopt(curl, CURLOPT_XFERINFOFUNCTION, curl_progress_cb);
            curl_easy_setopt(curl, CURLOPT_XFERINFODATA, &st);
            spinner_start(model_name);
            CURLcode r = curl_easy_perform(curl);
            spinner_stop();
            long hc = 0;
            curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &hc);
            // Шаг 4: наш progress-колбэк прерывает обмен через return 1, и libcurl
            // сообщает CURLE_ABORTED_BY_CALLBACK. Это таймаут тишины, а не Ctrl+C,
            // и для решения о повторе он должен выглядеть как таймаут.
            if (st.timed_out && r == CURLE_ABORTED_BY_CALLBACK) {
                r = CURLE_OPERATION_TIMEDOUT;
                if (!is_compact())
                    std::cout << C_YELLOW << "[таймаут: "
                              << (st.timeout_reason ? st.timeout_reason : "silence")
                              << ", получено " << st.full_content.size() << " Б]"
                              << C_RESET << std::endl;
            }
            if (hc == 200 && r == CURLE_OK) {
                http_out = hc; curl_out = r; body_out = st.full_content;
                ok = true; break;
            }
            if (g_stream_abort) {
                http_out = hc; curl_out = r; body_out = st.full_content;
                break;
            }
            // 302.ai маскирует несовместимые параметры как HTTP 400/401/404 с
            // err_code=-10003. Последовательно пробуем более совместимые payload.
            if (compatibility_stage < 4 &&
                st.full_content.find("-10003") != std::string::npos) {
                json candidate;
                bool changed = false;
                while (compatibility_stage < 4) {
                    candidate = compatible_model_request(baseLocal, compatibility_stage++,
                                                               profile.protocol);
                    if (candidate.dump() != jLocal.dump()) {
                        changed = true;
                        break;
                    }
                }
                if (changed) {
                    jLocal = candidate;
                    ApiRequestPlan compat_plan = build_api_request(model_name, jLocal, api_base, api_key);
                    if (!compat_plan.ok) { http_out = hc; curl_out = r; body_out = st.full_content; break; }
                    jsonLocal = compat_plan.body;
                    // Совместимый повтор не должен съедать сетевой retry.
                    ++retries;
                    if (!is_compact())
                        std::cout << C_YELLOW
                                  << "[302.ai отклонил параметры; повтор с совместимым payload]"
                                  << C_RESET << std::endl;
                    continue;
                }
            }
            // FIX(1.4.83): таймаут с УЖЕ полученным частичным ответом не повторяем.
            // Запрос дошёл, модель работала; повтор заставит её сделать то же ещё раз
            // (для bash-блоков это буквальное двойное выполнение команд).
            const bool partial_answer = !st.full_content.empty();
            const bool retryable = should_retry_request(hc, static_cast<long>(r),
                                                        st.full_content, partial_answer);
            if (partial_answer && r == CURLE_OPERATION_TIMEDOUT) {
                if (!is_compact())
                    std::cout << C_YELLOW
                              << "[Таймаут после частичного ответа: повтор отменён,"
                                 " чтобы не выполнить команды дважды]"
                              << C_RESET << std::endl;
            }
            if (!retryable || retries == 0) {
                http_out = hc; curl_out = r; body_out = st.full_content;
                break;
            }
            long wait_s = backoff;
            if (st.retry_after > 0 && st.retry_after <= API_MAX_RETRY_AFTER_S) wait_s = st.retry_after;
            if (!is_compact())
                std::cout << "\r\033[2K" << C_YELLOW << "["
                          << error_kind_name(classify_error(hc, static_cast<long>(r),
                                                            st.full_content))
                          << ": повтор через " << wait_s
                          << "с... (Ctrl+C — отмена)]" << C_RESET << std::flush;
            // Дробим паузу на слайсы по 200 мс — Ctrl+C прерывает ожидание сразу.
            {
                bool aborted_wait = false;
                for (long ms = 0; ms < wait_s * 1000; ms += POLL_SLICE_MS) {
                    if (g_stream_abort) { aborted_wait = true; break; }
                    std::this_thread::sleep_for(std::chrono::milliseconds(200));
                }
                if (aborted_wait || g_stream_abort) break;
            }
            backoff *= 2;
        }
        return ok;
    };

    { std::lock_guard<std::mutex> lock(g_stream_mutex); g_stream_abort = 0; g_in_streaming = 1; }

    StreamState state = {"", false, -1};
    long http_code = 0; CURLcode res = CURLE_OK;
    // Журнал транзакции: запрос уходит — ставим "sent" (текст последнего user,
    // без снимка контекста). Обрыв после этой точки отличим от "не отправлено".
    {
        std::string last_user;
        for (size_t i = G.messages.size(); i-- > 0; ) {
            if (G.messages[i].value("role", std::string()) == "user") {
                last_user = G.messages[i].value("content", std::string());
                break;
            }
        }
        if (last_user.size() > 4000) last_user.resize(4000);
        inflight_write("sent", last_user);
    }
    bool ok = do_attempt(G.model, state.full_content, http_code, res);

    // FIX(1.4.86): пустой content при finish_reason=stop. Модель обрывается,
    // не выдав ответа (наблюдалось ~2.5% запросов deepseek/deepseek-v4.1-flash-1017:
    // content=null, reasoning_content=обрывок мысли). Повторяем запрос,
    // прежде чем показать ошибку. Прерывание пользователем уважаем.
    for (int empty_try = 0; ok && http_code == 200 && empty_try < 2; ++empty_try) {
        bool empty_answer = false;
        try {
            json ej = json::parse(state.full_content, nullptr, false);
            if (!ej.is_discarded() && ej.contains("choices") && !ej["choices"].empty()) {
                auto& em = ej["choices"][0]["message"];
                if (em.contains("content")) {
                    const auto& ec = em["content"];
                    if (ec.is_null()) empty_answer = true;
                    else if (ec.is_string() && ec.get<std::string>().empty()) empty_answer = true;
                } else {
                    empty_answer = true;
                }
            }
        } catch (...) {}
        if (!empty_answer) break;
        if (g_stream_abort) break;
        if (!is_compact())
            std::cout << C_YELLOW << "[Пустой ответ модели, повтор "
                      << (empty_try + 1) << "/2...]" << C_RESET << std::endl;
        std::string retry_body; long retry_hc = 0; CURLcode retry_cr = CURLE_OK;
        if (!do_attempt(G.model, retry_body, retry_hc, retry_cr)) break;
        if (retry_hc != 200) break;
        state.full_content = retry_body;
        http_code = retry_hc; res = retry_cr;
    }

    std::string used_model = G.model;
    if (!ok && !g_stream_abort &&
        (http_code == 429 || (http_code >= 500 && http_code < 600))) {
        if (!is_compact())
            std::cout << C_YELLOW << "[Auto-fallback: " << G.model
                      << " недоступна (HTTP " << http_code
                      << "), пробую другую модель...]" << C_RESET << std::endl;
        for (auto& fm : FALLBACK_MODELS) {
            if (fm == G.model || fm == used_model) continue;
            std::string body; long hc = 0; CURLcode cr = CURLE_OK;
            if (do_attempt(fm, body, hc, cr) && hc == 200) {
                state.full_content = body;
                http_code = hc; res = cr;
                used_model = fm;
                if (!is_compact())
                    std::cout << C_GREEN << "[Auto-fallback OK: " << fm << "]"
                              << C_RESET << std::endl;
                break;
            }
            if (g_stream_abort) break;
        }
    }

    spinner_stop();
    { std::lock_guard<std::mutex> lock(g_stream_mutex); g_in_streaming = 0; }

    bool was_aborted = false;
    { std::lock_guard<std::mutex> lock(g_stream_mutex); if (g_stream_abort) { was_aborted = true; g_stream_abort = 0; } }
    if (was_aborted) {
        aborted = true;
        dump_raw_any(state.full_content, http_code, "aborted");
        inflight_clear();   // прервано пользователем — не потеря, журнал закрываем
        if (!is_compact()) std::cout << "\n" << C_YELLOW << "[Запрос прерван]" << C_RESET << std::endl;
        return "";
    }
    if (res != CURLE_OK) {
        ErrorKind ek = classify_error(http_code, static_cast<long>(res), state.full_content);
        dump_raw_any(state.full_content, http_code, "curl_error", ek);
        std::cerr << C_RED << "curl: " << curl_easy_strerror(res)
                  << " [ошибка: " << error_kind_name(ek) << "]" << C_RESET << std::endl;
        if (const char* h = error_hint(ek); h && *h)
            std::cerr << C_YELLOW << "[" << h << "]" << C_RESET << std::endl;
        return "";
    }
    if (http_code != 200) {
        ErrorKind ek = classify_error(http_code, 0, state.full_content);
        dump_raw_any(state.full_content, http_code, "http_non200", ek);
        std::cerr << C_RED << "[HTTP " << http_code << " / " << error_kind_name(ek) << "] "
                  << state.full_content.substr(0, 300) << C_RESET << std::endl;
        if (const char* h = error_hint(ek); h && *h)
            std::cerr << C_YELLOW << "[" << h << "]" << C_RESET << std::endl;
        return "";
    }

    // Информируем пользователя, если реально отвечала fallback-модель
    if (used_model != G.model && !is_compact()) {
        std::cout << C_GRAY << "[ответ получен от: " << used_model << "]"
                  << C_RESET << std::endl;
    }

    {
        if (G.debug_raw) {
            try {
                std::ofstream df(get_home_dir() + "/tmp/api_raw.json");
                if (df.is_open()) { df << state.full_content; df.close(); }
                json dj = json::parse(state.full_content, nullptr, false);
                std::string info = "не JSON с choices";
                if (!dj.is_discarded() && dj.contains("choices") && !dj["choices"].empty()) {
                    auto& ch = dj["choices"][0];
                    auto& m = ch["message"];
                    std::string fr = "?";
                    if (ch.contains("finish_reason") && ch["finish_reason"].is_string())
                        fr = ch["finish_reason"].get<std::string>();
                    std::string ct = "absent"; size_t clen = 0, rlen = 0;
                    if (m.contains("content")) {
                        if (m["content"].is_null()) ct = "null";
                        else { ct = m["content"].type_name();
                               if (m["content"].is_string()) clen = m["content"].get<std::string>().size(); }
                    }
                    if (m.contains("reasoning_content") && m["reasoning_content"].is_string())
                        rlen = m["reasoning_content"].get<std::string>().size();
                    info = "finish=" + fr + " content=" + ct + "/" + std::to_string(clen) + "B"
                         + " reasoning=" + std::to_string(rlen) + "B";
                }
                std::cout << C_GRAY << "[debug: " << info << " raw="
                          << state.full_content.size() << "B -> ~/tmp/api_raw.json]"
                          << C_RESET << std::endl;
            } catch (...) {}
        }
        bool json_ok = false;
        try {
            json j = json::parse(state.full_content);
            json_ok = true;
            if (j.contains("content") && j["content"].is_array()) {
                std::string text;
                for (const auto& block : j["content"]) {
                    if (block.is_object() && block.value("type", "") == "text" &&
                        block.contains("text") && block["text"].is_string())
                        text += block["text"].get<std::string>();
                }
                if (!text.empty())
                    state.full_content = text;
                else
                    state.full_content = "[Ошибка API: модель вернула пустой текстовый ответ]";
            } else if (j.count("choices") && !j["choices"].empty()) {
                auto& choice = j["choices"][0];
                if (choice.count("message") && choice["message"].count("content")) {
                    const auto& content = choice["message"]["content"];
                    if (content.is_string()) {
                        state.full_content = content.get<std::string>();
                    } else if (content.is_null()) {
                        std::string reason = "unknown";
                        if (choice.contains("finish_reason") &&
                            choice["finish_reason"].is_string()) {
                            reason = choice["finish_reason"].get<std::string>();
                        }
                        // reasoning-модели (deepseek-v4.1 и др.) иногда кладут
                        // весь текст в reasoning_content, оставляя content=null.
                        // Не теряем ответ: берём рассуждение как тело.
                        std::string alt;
                        for (const char* k : {"reasoning_content", "reasoning"}) {
                            if (choice["message"].contains(k) &&
                                choice["message"][k].is_string()) {
                                std::string v = choice["message"][k].get<std::string>();
                                if (!v.empty()) { alt = v; break; }
                            }
                        }
                        if (!alt.empty()) {
                            state.full_content = alt;
                        } else {
                            state.full_content =
                                "[Ошибка API: модель вернула пустой content "
                                "(finish_reason=" + reason + ")]";
                        }
                    } else {
                        state.full_content = content.dump();
                    }
                }
            } else if (j.count("error")) {
                // OpenRouter/302 кладут ошибку в {"error": {...}} при HTTP 200.
                std::string emsg = "unknown error";
                if (j["error"].is_string()) {
                    emsg = j["error"].get<std::string>();
                } else if (j["error"].is_object() &&
                           j["error"].contains("message") &&
                           j["error"]["message"].is_string()) {
                    emsg = j["error"]["message"].get<std::string>();
                }
                state.full_content = "[Ошибка API: " + emsg + "]";
            }
            if (j.count("usage") && j["usage"].is_object()) {
                int prompt_tokens = j["usage"].value("prompt_tokens", 0);
                int completion_tokens = j["usage"].value("completion_tokens", 0);
                if (prompt_tokens == 0)
                    prompt_tokens = j["usage"].value("input_tokens", 0);
                if (completion_tokens == 0)
                    completion_tokens = j["usage"].value("output_tokens", 0);
                G.total_prompt_tokens += prompt_tokens;
                G.total_completion_tokens += completion_tokens;
            }
        } catch (const json::parse_error& e) {
            // 200, но не-JSON: HTML-капча, plain-текст прокси и т.п.
            std::string head = state.full_content.substr(0, 200);
            // Заменяем управляющие символы, чтобы не сломать рендер.
            for (char& ch : head) if ((unsigned char)ch < 0x20 && ch != '\n' && ch != '\t') ch = '?';
            std::string msg = "[Ответ API не является JSON (HTTP " +
                              std::to_string(http_code) + "): " + head + "]";
            if (!is_compact())
                std::cerr << C_RED << "[parse: " << e.what() << "]" << C_RESET << std::endl;
            return msg;
        } catch (const json::exception& e) {
            // Структура JSON неожиданная: не роняем весь клиент.
            std::string head = state.full_content.substr(0, 200);
            for (char& ch : head) {
                if ((static_cast<unsigned char>(ch) < 0x20) &&
                    ch != '\n' && ch != '\t') ch = '?';
            }
            std::string msg = "[Ошибка структуры ответа API: " +
                              std::string(e.what()) + "]";
            if (!is_compact())
                std::cerr << C_RED << "[json: " << e.what() << "] " << head
                          << C_RESET << std::endl;
            return msg;
        }
        if (!json_ok) return "";
    }
    
    inflight_mark("received");
    state.full_content = strip_ds_safety(state.full_content);
    // Если от ответа остался только блок модерации — говорим прямо, а не молчим:
    // пустая строка здесь означала бы тишину и незакрытый журнал.
    if (state.full_content.empty())
        state.full_content = "[Ответ API: пришёл только блок модерации 302.ai, текста нет]";
    return sanitize_utf8(state.full_content);
}

// ─────────────────────────── Обработка ответа ────────────────
// Выводит ответ красиво, обрабатывает bash-команды
// aborted — если ответ был прерван, не добавляем его в историю
// ── Внутренний монолог (think) ───────────────────────────────
// Блоки think — дренаж рассуждения: не попадают в контекст,
// хранятся в ~/tmp/think_log.md. Показ переключается /think on|off.
static void log_think(const std::string& text) {
    if (text.empty()) return;
    const char* h = getenv("HOME");
    std::string path = std::string(h ? h : "/tmp") + "/tmp/think_log.md";
    try {
        std::ofstream f(path, std::ios::app);
        if (!f.is_open()) return;
        time_t tt = time(nullptr); struct tm tmv; localtime_r(&tt, &tmv);
        char buf[32]; std::strftime(buf, sizeof(buf), "%d.%m %H:%M:%S", &tmv);
        f << "[" << buf << "]\n" << text << "\n---\n"; f.close();
        ::chmod(path.c_str(), 0600);
    } catch (...) {}
}
static void strip_think(std::string& text, bool show) {
    std::string out; out.reserve(text.size());
    size_t pos = 0;
    while (pos < text.size()) {
        size_t ts = text.find("```think", pos);
        if (ts == std::string::npos) { out.append(text, pos, std::string::npos); break; }
        if (ts > pos) out.append(text, pos, ts - pos);   // текст ПЕРЕД блоком
        size_t after = ts + 8;
        size_t nl = after;
        while (nl < text.size() && (text[nl] == ' ' || text[nl] == '\t')) ++nl;
        if (!(nl < text.size() && (text[nl] == '\n' || text[nl] == '\r'))) {
            out.append(text, pos, after - pos); pos = after; continue;
        }
        size_t cs = nl;
        if (cs < text.size() && text[cs] == '\r') ++cs;
        if (cs < text.size() && text[cs] == '\n') ++cs;
        size_t ce = text.find("```", cs);
        if (ce == std::string::npos) { out.append(text, pos, std::string::npos); break; }
        std::string inner = text.substr(cs, ce - cs);
        log_think(inner);
        if (show) { out += C_GRAY "[think]\n"; out += inner; out += C_RESET "\n"; }
        pos = ce + 3;
        if (pos < text.size() && text[pos] == '\n') ++pos;
    }
    text = out;
}

// Проверка потери вывода (18.12, просьба Дениса): после печати ответа ищем
// его текст в панели tmux; если не нашли — печатаем повторно и пишем лог.
static std::string vis_norm(const std::string& s) {
    std::string o; o.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) {
            if ((c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'))
                o.push_back(static_cast<char>(std::tolower(c)));
            ++i;
        } else if (c == 0xD0 || c == 0xD1) {
            if (i + 1 < s.size() && (static_cast<unsigned char>(s[i+1]) & 0xC0) == 0x80) {
                o.push_back(s[i]); o.push_back(s[i+1]);
                i += 2;
            } else ++i;
        } else {
            size_t len = 1;
            if ((c & 0xE0) == 0xC0) len = 2;
            else if ((c & 0xF0) == 0xE0) len = 3;
            else if ((c & 0xF8) == 0xF0) len = 4;
            i += len;
        }
    }
    return o;
}

static std::string vis_strip_code(const std::string& s) {
    const std::string fence(3, static_cast<char>(96));
    std::string out;
    bool in_code = false;
    size_t pos = 0;
    while (pos <= s.size()) {
        size_t nl = s.find('\n', pos);
        std::string line = (nl == std::string::npos) ? s.substr(pos) : s.substr(pos, nl - pos);
        bool is_fence = (line.size() >= 3 && line.compare(0, 3, fence) == 0);
        if (is_fence) in_code = !in_code;
        else if (!in_code) { out += line; out += '\n'; }
        if (nl == std::string::npos) break;
        pos = nl + 1;
    }
    return out;
}

static std::string tmux_capture_tail(int lines) {
    const char* pane = getenv("TMUX_PANE");
    if (!pane || !*pane) return "";
    std::string cmd = std::string("tmux capture-pane -p -t ") + shell_escape(pane)
        + " -S -" + std::to_string(lines) + " 2>/dev/null";
    FILE* f = popen(cmd.c_str(), "r");
    if (!f) return "";
    std::string out; char buf[4096]; size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) out.append(buf, n);
    pclose(f);
    return out;
}

static void verify_output_visible(const std::string& content) {
    if (!getenv("TMUX_PANE")) return;
    std::string visible = vis_strip_code(content);
    std::string n = vis_norm(visible);
    if (n.size() < 24) return;
    size_t tail = n.size() > 28 ? 28 : n.size();
    std::string probe = n.substr(n.size() - tail);
    size_t off = 0;
    while (off + 1 < probe.size() && (static_cast<unsigned char>(probe[off]) & 0xC0) == 0x80) ++off;
    probe = probe.substr(off);
    if (probe.size() < 12) return;
    std::string pane = tmux_capture_tail(400);
    std::string pn = vis_norm(pane);
    if (pn.find(probe) != std::string::npos) return;
    const char* h = getenv("HOME");
    std::string logp = std::string(h ? h : "/tmp") + "/tmp/output_loss.log";
    { std::ofstream lf(logp, std::ios::app);
      if (lf) { time_t tt = time(nullptr); char tb[32];
                strftime(tb, sizeof tb, "%F %T", localtime(&tt));
                lf << tb << " текст ответа не найден в панели, " << content.size() << " B\n"; } }
    std::cout << "\n" << C_YELLOW
              << "[проверка вывода: текст ответа не найден в панели — печатаю повторно]"
              << C_RESET << "\n";
    std::cout.flush();
    while (!visible.empty() && (visible.back() == '\n' || visible.back() == '\r' || visible.back() == ' '))
        visible.pop_back();
    if (!visible.empty()) print_assistant_text(visible, false);
    std::cout.flush();
}

void process_response(const std::string &content_in, bool aborted, size_t msgs_before = 0) {
    if (content_in.empty()) return;
    watch_suspicious_text(content_in, "resp");
    std::string _think_body = content_in;
    strip_think(_think_body, G.think);
    _think_body = junk_filter_text(_think_body);  // 23.12: срез хвостового мусора
    {
        std::string _bh = collect_susp_hits(_think_body, kSuspBlock, kSuspBlockN);
        if (!_bh.empty()) {
            _think_body = "[Ответ заблокирован: служебные маркеры. См. ~/tmp/dsml_watch.log — переотправь обычным текстом/bash-блоками.]";  // 23.12: без имён маркеров, чтобы не подкармливать контекст
        }
    }
    const std::string& content = _think_body;
    if (content.empty()) { inflight_clear(); return; }   // был только think — транзакция закрыта

    if (aborted) {
        print_assistant_text(content);
        const char* prompt = is_compact()
            ? C_YELLOW "(y/n) " C_RESET
            : C_YELLOW "[Ответ прерван. Сохранить в историю? (y/n | д/н)]: " C_RESET;
        if (ask_yes_no(prompt) != 1) {
            if (msgs_before > 0 && msgs_before <= G.messages.size()) {
                G.messages.resize(msgs_before);
            } else if (!G.messages.empty() && G.messages.back().value("role", "") == "user") {
                G.messages.pop_back();
            }
            note_gray("[Частичный ответ отброшен]");
            return;
        }
        G.messages.push_back({{"role", "assistant"}, {"content", content}});
        return;
    }

    // ── Ищем bash-блоки в ответе (```bash / ```sh, пробелы в info-string) ──
    auto find_closing = [](const std::string &text, size_t from) -> size_t {
        size_t pos = from;
        while (pos < text.size()) {
            auto p = text.find("```", pos);
            if (p == std::string::npos) return std::string::npos;
            auto after = p + 3;
            if (after >= text.size()) return p;
            unsigned char c = static_cast<unsigned char>(text[after]);
            bool word = (c == '_') || (c >= '0' && c <= '9') ||
                        (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
            if (!word) return p;
            pos = p + 3;
        }
        return std::string::npos;
    };

    // true if fence language is bash/sh (case-insensitive), allows spaces
    auto is_exec_fence = [](const std::string &text, size_t ts, size_t &code_start) -> bool {
        if (ts + 3 > text.size() || text.compare(ts, 3, "```") != 0) return false;
        size_t i = ts + 3;
        while (i < text.size() && (text[i] == ' ' || text[i] == '\t')) ++i;
        auto is_alpha = [](char c) {
            return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
        };
        size_t lang_s = i;
        while (i < text.size() && is_alpha(text[i])) ++i;
        if (lang_s == i) return false;
        std::string lang = text.substr(lang_s, i - lang_s);
        for (char &c : lang) if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
        if (lang != "bash" && lang != "sh") return false;
        while (i < text.size() && text[i] != '\n' && text[i] != '\r') ++i;
        if (i < text.size() && text[i] == '\r') ++i;
        if (i < text.size() && text[i] == '\n') ++i;
        code_start = i;
        return true;
    };

    struct BBlock { size_t tag_s, code_s, code_e, blk_e; std::string code; };
    auto find_bash_blocks = [&](const std::string &text) {
        std::vector<BBlock> bbs;
        // FIX(think-exec): регионы ```think ... ``` заменяем пробелами в копии.
        // Смещения сохраняются 1:1, поэтому блоки ищутся по оригиналу, но примеры
        // bash-блоков ВНУТРИ рассуждения больше не выполняются.
        std::string scan = text;
        {
            size_t p = 0;
            while ((p = scan.find("```think", p)) != std::string::npos) {
                size_t e = scan.find("```", p + 8);
                size_t stop = (e == std::string::npos) ? scan.size() : (e + 3);
                for (size_t k = p; k < stop && k < scan.size(); ++k) scan[k] = 32;
                if (e == std::string::npos) break;
                p = e + 3;
            }
        }
        size_t pos = 0;
        while (pos < text.size()) {
            auto ts = scan.find("```", pos);
            if (ts == std::string::npos) break;
            size_t cs = 0;
            if (!is_exec_fence(scan, ts, cs)) { pos = ts + 3; continue; }
            auto ce = find_closing(scan, cs);
            if (ce == std::string::npos) break;
            auto be = ce + 3;
            if (be < text.size() && text[be] == '\n') be++;
            std::string code = text.substr(cs, ce - cs);
            bbs.push_back({ts, cs, ce, be, code});
            pos = be;
        }
        return bbs;
    };

    // chain_autorun живёт на уровне всего process_response и сохраняет состояние
    // между вызовами render_and_execute, чтобы 'a' покрывало всю цепочку
    // (все ответы модели до MAX_BASH_CHAIN), а не только текущий ответ.
    // Сбрасывается автоматически при следующем вводе пользователя — process_response
    // вызывается заново, и переменная создаётся со значением false.
    bool chain_autorun = false;

    // ── Функция: вывести ответ по частям, останавливаясь на bash-блоках ──
    // leftover — текст после последнего bash-блока (не рендерится, ждёт результатов)
    auto render_and_execute = [&](const std::string &text, std::string &leftover) -> std::string {
        leftover = "";
        // Trim trailing whitespace/newlines for rendering and bash detection
        std::string t = text;
        while (!t.empty() && (t.back() == '\n' || t.back() == '\r' || t.back() == ' ')) t.pop_back();
        
        auto bbs = find_bash_blocks(t);
        if (bbs.empty()) {
            print_assistant_text(t);
            return "";
        }

        if (!is_compact() && !G.fire)
            std::cout << "\n" << C_BOLD << C_CYAN << "[Ассистент]:" << C_RESET << "\n";

        std::string combined_result;
        size_t cur = 0;
        bool nochain_hit = false;
        int total = static_cast<int>(bbs.size());
        // chain_autorun захвачен снаружи по ссылке (см. объявление выше).

        for (int i = 0; i < total; ++i) {
            // Текст до bash-блока
            if (bbs[i].tag_s > cur) {
                std::string chunk = text.substr(cur, bbs[i].tag_s - cur);
                if (G.fire) {
                    while (!chunk.empty() &&
                           (chunk.back() == '\n' || chunk.back() == '\r' || chunk.back() == ' '))
                        chunk.pop_back();
                }
                if (!chunk.empty()) {
                    render_markdown(chunk);
                }
            }
            // Сам bash-блок (визуально) — в FIRE полностью скрыт.
            if (!G.fire) {
                std::string chunk = text.substr(bbs[i].tag_s, bbs[i].blk_e - bbs[i].tag_s);
                if (!chunk.empty()) render_markdown(chunk);
            }
            std::cout << std::flush;

            // Выполняем (флаг chain_autorun общий для всей цепочки)
            // NOCHAIN: маркер в коде блока — выполнить и НЕ отправлять результат
            // модели. Нужно для голосового режима: say отзвучал -> сразу приглашение.
            bool nochain = has_nochain_marker(bbs[i].code);
            std::string res = execute_single_bash(bbs[i].code, i, total, chain_autorun);
            if (nochain) { nochain_hit = true; cur = t.size(); break; }
            if (!res.empty()) {
                if (!combined_result.empty()) combined_result += "\n---\n";
                if (total > 1) combined_result += "[Блок " + std::to_string(i+1) + "]:\n";
                combined_result += res;
            }
            cur = bbs[i].blk_e;
        }

        // Текст после последнего блока — НЕ рендерим, сохраняем как leftover
        if (!nochain_hit && cur < t.size()) {
            leftover = t.substr(cur);
        }
        if (!is_compact() && !G.fire) std::cout << std::endl;
        return combined_result;
    };

    // ── Основная логика ──
    // FIX(BUG3): раньше leftover был один слот и перетирался на каждой
    // итерации цепочки — текст ПОСЛЕ bash-блока у всех ответов кроме
    // последнего молча терялся. Теперь аккумулируем в вектор и печатаем
    // все в исходном порядке после завершения цепочки.
    std::vector<std::string> leftovers;
    std::string leftover;
    std::string cmd_result = render_and_execute(content, leftover);
    if (!leftover.empty()) leftovers.push_back(leftover);

    // В контекст сохраняем весь ответ целиком (leftover будет показан после результатов)
    G.messages.push_back({{"role", "assistant"}, {"content", content}});

    // ── Блоки subagent: запуск детей, результат уйдёт модели в цепочке ──
    {
        std::string subres = subagent_handle_blocks(content);
        if (!subres.empty()) {
            if (!cmd_result.empty()) cmd_result += "\n---\n";
            cmd_result += subres;
        }
    }

    // Цикл: если были bash-результаты, отправляем модели
    bool chain_error = false, chain_aborted_flag = false;
    const int max_chain = (G.max_bash_chain > 0 ? G.max_bash_chain : 48);
    for (int chain = 0; chain < max_chain && !cmd_result.empty(); ++chain) {
        // D8: chain progress
        if (!is_compact() && !G.fire) {
            std::cout << C_CYAN << C_BOLD << "[bash chain " << (chain + 1)
                      << "/" << max_chain << "]" << C_RESET << std::endl;
        }
        // Отправляем результат bash модели
        std::string user_msg = "[Результат выполнения команды]:\n" + cmd_result;
        {
            json um;
            um["role"] = "user";
            um["content"] = clamp_message_content(user_msg);
            std::vector<std::string> _imgs;
            extract_img_markers(user_msg, _imgs);
            if (!_imgs.empty()) um["images"] = _imgs;
            G.messages.push_back(um);
        }

        bool chain_aborted = false;
        std::string next = do_api_request(chain_aborted);
        strip_think(next, G.think);
        // FIX(1.4.86-patch): обрыв цепочки на сетевом сбое или пустом ответе.
        // Раньше после одной неудачи клиент выходил в приглашение, и ход
        // выглядел оборванным на полуслове. Повторяем запрос с паузой.
        for (int api_try = 0; next.empty() && !chain_aborted && api_try < 2; ++api_try) {
            if (!is_compact())
                std::cout << C_YELLOW << "[Ответ не получен, повтор "
                          << (api_try + 1) << "/2...]" << C_RESET << std::endl;
            std::this_thread::sleep_for(std::chrono::seconds(3));
            next = do_api_request(chain_aborted);
            strip_think(next, G.think);
        }
        if (next.empty()) {
            // API не ответил — оставляем результат bash в контексте,
            // чтобы модель увидела его при следующем запросе (не теряем вывод).
            std::cerr << C_RED
                      << "[Ответ модели не получен. Результат bash сохранён в контексте."
                      << " Повторить: /retry]"
                      << C_RESET << std::endl;
            chain_error = true;
            break;
        }

        if (chain_aborted) {
            print_assistant_text(next);
            note_yellow("[Ответ прерван]");
            chain_aborted_flag = true;
            break;
        }

        std::string next_leftover;
        cmd_result = render_and_execute(next, next_leftover);
        G.messages.push_back({{"role", "assistant"}, {"content", next}});
        // FIX(18.12): блоки subagent в продолжении цепочки (ответ после
        // результата bash) тоже запускают детей. Раньше handle_blocks
        // вызывался только для первого ответа хода.
        {
            std::string subres = subagent_handle_blocks(next);
            if (!subres.empty()) {
                if (!cmd_result.empty()) cmd_result += "\n---\n";
                cmd_result += subres;
            }
        }
        // FIX(BUG3): накапливаем хвост каждого ответа, не перетираем.
        if (!next_leftover.empty()) leftovers.push_back(next_leftover);
    }

    // FIX(BUG3): печатаем хвосты ВСЕХ ответов цепочки (а не только последнего).
    if (!chain_aborted_flag) {
        for (auto lo : leftovers) {
            if (G.fire) {
                size_t k = 0;
                while (k < lo.size() &&
                       (lo[k] == '\n' || lo[k] == '\r' || lo[k] == ' ')) ++k;
                lo.erase(0, k);
            }
            if (!lo.empty()) print_assistant_text(lo, false);
        }
    }

    // Явный маркер, если цепочка не смогла продолжиться (18.12: видим даже в compact).
    if (!cmd_result.empty() && !chain_aborted_flag) {
        if (chain_error) {
            std::cout << C_YELLOW << "[bash chain прерван ошибкой API — остаток не отправлен]"
                      << C_RESET << std::endl;
        } else {
            {
                std::string _t = std::string("[Результат выполнения команды]:\n") + cmd_result;
                json um;
                um["role"] = "user";
                um["content"] = clamp_message_content(_t);
                std::vector<std::string> _imgs;
                extract_img_markers(_t, _imgs);
                if (!_imgs.empty()) um["images"] = _imgs;
                G.messages.push_back(um);
            }
            std::cout << C_YELLOW << "[bash chain: достигнут лимит " << max_chain
                      << " шагов; последний результат сохранён в контексте — напиши «дальше»]"
                      << C_RESET << std::endl;
            const char* _h = getenv("HOME");
            std::ofstream lf(std::string(_h ? _h : "/tmp") + "/tmp/chain_limit.log", std::ios::app);
            if (lf) { time_t tt = time(nullptr); char tb[32];
                strftime(tb, sizeof tb, "%F %T", localtime(&tt));
                lf << tb << " лимит " << max_chain << ", результат " << cmd_result.size() << " B\n"; }
        }
    }

    // Проверка, что напечатанный текст реально на экране (просьба Дениса 18.12)
    verify_output_visible(content);

    // Автосохранение: пишем всегда, уведомляем раз в 24 сообщения
    if (G.history_enabled && G.messages.size() > 2) save_history(G.messages.size() % HISTORY_NOTIFY_EVERY != 0);
    inflight_clear();  // транзакция закрыта: ответ в памяти и история записана
}

// ─────────────────────────── Команды ──────────────────────────
void cmd_update() {
    if (g_dry_run) {
        std::cout << C_YELLOW << "[DRY-RUN: /update пропущен (обновление не выполнено)]"
                  << C_RESET << std::endl;
        return;
    }
    std::string home = get_home_dir();
    std::string url = "https://raw.githubusercontent.com/swarik/Chat-Assist/main/sw_chat.cpp";
    std::string new_src = home + "/tmp/sw_chat_new.cpp";
    std::string new_bin = home + "/tmp/sw_chat_new";
    // Единый источник истины: где реально установлен бинарник (через /proc/self/exe).
    auto find_current_bin = [&home]() -> std::string {
        char buf[4096];
        ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
        if (n > 0) {
            buf[n] = '\0';
            std::string p(buf);
            if (access(p.c_str(), X_OK) == 0) return p;
        }
        std::vector<std::string> cands = {
            home + "/sw_chat",
            home + "/.local/bin/sw_chat"
        };
        for (auto& p : cands) if (access(p.c_str(), X_OK) == 0) return p;
        return home + "/sw_chat";
    };
    std::string cur_bin = find_current_bin();
    std::cout << C_GRAY << "[update] Текущий бинарник: " << cur_bin << C_RESET << std::endl;

    // Единый источник истины: где лежит локальный исходник.
    // Ищем первый существующий из типичных мест; если ничего нет — вернём
    // путь по умолчанию (первый кандидат). Тот же путь используется для
    // записи нового исходника в шаге 7c, чтобы diff и запись не расходились.
    auto local_src_path = [&home]() -> std::string {
        std::vector<std::string> cands = {
            home + "/tmp/sw_chat.cpp",
            home + "/sw_chat.cpp",
            home + "/tmp/sw_chat.cpp.bak",
            home + "/sw_chat.cpp.bak"
        };
        for (auto& pth : cands) {
            if (access(pth.c_str(), R_OK) == 0) return pth;
        }
        return home + "/tmp/sw_chat.cpp";
    };
    const std::string src_path_local = local_src_path();
    std::cout << C_GRAY << "[update] Локальный исходник: " << src_path_local << C_RESET << std::endl;

    // 1. Скачать новый исходник
    std::cout << C_YELLOW << "[update] Скачиваю обновление..." << C_RESET << std::endl;

    CurlPtr curl_owner(curl_easy_init());
    CURL *curl = curl_owner.get();
    if (!curl) {
        std::cerr << C_RED << "[update: curl init failed]" << C_RESET << std::endl;
        return;
    }

    std::string src_body;
    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, WriteCallback);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &src_body);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 30L);
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);

    CURLcode res = curl_easy_perform(curl);
    long http_code = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &http_code);
    // (RAII: cleanup автоматически)

    if (res != CURLE_OK) {
        std::cerr << C_RED << "[update: download failed: " << curl_easy_strerror(res) << "]" << C_RESET << std::endl;
        return;
    }
    if (http_code != 200) {
        std::cerr << C_RED << "[update: HTTP " << http_code << "]" << C_RESET << std::endl;
        return;
    }
    if (src_body.size() < 100) {
        std::cerr << C_RED << "[update: файл слишком маленький, прерывание]" << C_RESET << std::endl;
        return;
    }

    // 2. Проверить версию — извлечь APP_VERSION из скачанного файла
    auto extract_version = [](const std::string& src) -> std::string {
        std::string marker = "#define APP_VERSION \"";
        size_t pos = src.find(marker);
        if (pos == std::string::npos) return "";
        pos += marker.size();
        size_t end = src.find("\"", pos);
        if (end == std::string::npos) return "";
        return src.substr(pos, end - pos);
    };

    // Сравнение версий "1.2.3" > "1.0.3" и т.д.
    auto version_greater = [](const std::string& remote, const std::string& local) -> bool {
        auto split = [](const std::string& s) {
            std::vector<int> parts;
            std::stringstream ss(s);
            std::string token;
            while (std::getline(ss, token, '.')) {
                // take leading digits only: "37-beta" -> 37
                size_t i = 0;
                while (i < token.size() && token[i] >= '0' && token[i] <= '9') ++i;
                if (i == 0) { parts.push_back(0); continue; }
                try { parts.push_back(std::stoi(token.substr(0, i))); }
                catch (...) { parts.push_back(0); }
            }
            return parts;
        };
        auto rv = split(remote);
        auto lv = split(local);
        size_t n = std::max(rv.size(), lv.size());
        while (rv.size() < n) rv.push_back(0);
        while (lv.size() < n) lv.push_back(0);
        for (size_t i = 0; i < n; i++) {
            if (rv[i] > lv[i]) return true;
            if (rv[i] < lv[i]) return false;
        }
        return false;
    };

    std::string remote_ver = extract_version(src_body);
    std::string local_ver  = APP_VERSION;

    std::cout << C_GRAY << "[update] Локальная версия:  " << local_ver << C_RESET << std::endl;
    std::cout << C_GRAY << "[update] Удалённая версия: " << remote_ver << C_RESET << std::endl;

    if (remote_ver.empty()) {
        std::cerr << C_RED << "[update: не удалось определить версию на сервере]" << C_RESET << std::endl;
        return;
    }

    if (!version_greater(remote_ver, local_ver)) {
        std::cout << C_GREEN << "[update] Уже последняя версия (" << local_ver << ")!" << C_RESET << std::endl;
        return;
    }

    std::cout << C_YELLOW << "[update] Доступна новая версия: " << remote_ver << C_RESET << std::endl;

    // D6: brief colored "diff" / changelog preview vs local source
    {
        std::string local_src;
        {
            std::ifstream lf(src_path_local);
            if (lf.is_open()) {
                local_src.assign((std::istreambuf_iterator<char>(lf)),
                                 std::istreambuf_iterator<char>());
            }
        }
        auto interesting = [](const std::string& line) -> bool {
            if (line.find("APP_VERSION") != std::string::npos) return true;
            if (line.find("void cmd_") != std::string::npos) return true;
            if (line.find("static void cmd_") != std::string::npos) return true;
            if (line.find("/help") != std::string::npos) return true;
            if (line.find("void print_help") != std::string::npos) return true;
            if (line.find("#define ") != std::string::npos) return true;
            if (line.find("CHANGELOG") != std::string::npos || line.find("Changelog") != std::string::npos) return true;
            if (line.find("api_base") != std::string::npos) return true;
            return false;
        };
        std::unordered_set<std::string> local_lines;
        {
            std::istringstream ss(local_src);
            std::string line;
            while (std::getline(ss, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (interesting(line)) local_lines.insert(line);
            }
        }
        std::vector<std::string> added;
        {
            std::istringstream ss(src_body);
            std::string line;
            while (std::getline(ss, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (!interesting(line)) continue;
                if (!local_lines.count(line)) added.push_back(line);
            }
        }
        std::cout << C_GRAY << "[update] remote size: " << src_body.size()
                  << " bytes (local src: " << local_src.size() << ")" << C_RESET << std::endl;
        if (added.empty()) {
            std::cout << C_GRAY << "[update] changelog: no marked feature-lines delta (version bump only?)"
                      << C_RESET << std::endl;
        } else {
            std::cout << C_GREEN << "[update] new/interesting lines (+"
                      << added.size() << ", show up to 20):" << C_RESET << std::endl;
            size_t shown = 0;
            for (auto& ln : added) {
                std::string s = ln;
                if (s.size() > 120) s = s.substr(0, 117) + "...";
                std::cout << C_GREEN << "  + " << C_RESET << s << std::endl;
                if (++shown >= 20) break;
            }
        }
    }

    // Запрашиваем согласие пользователя
    {
        const char* upd_prompt = is_compact()
            ? C_YELLOW "(y/n) " C_RESET
            : C_YELLOW "[update] Установить обновление? (y/n | д/н): " C_RESET;
        if (ask_yes_no(upd_prompt) != 1) {
            std::cout << C_GRAY << "[update] Обновление отменено пользователем]" << C_RESET << std::endl;
            return;
        }
    }

    // 3. Сохранить новый исходник
    {
        std::ofstream out(new_src);
        if (!out.is_open()) {
            std::cerr << C_RED << "[update: не удалось сохранить " << new_src << "]" << C_RESET << std::endl;
            return;
        }
        out << src_body;
        out.close();
    }

    // 4. Скомпилировать
    std::cout << C_YELLOW << "[update] Компиляция..." << C_RESET << std::endl;
    std::string compile_cmd =
        "CXX=\"${CXX:-g++}\"; command -v \"$CXX\" >/dev/null 2>&1 || CXX=clang++; "
        "\"$CXX\" -std=c++17 -O2 -I" + shell_escape(home + "/.local/include") + " -o "
        + shell_escape(new_bin) + " " + shell_escape(new_src) + " -lreadline -lcurl -lpthread 2>&1";
    std::string compile_out;
    {
        PopenPtr pipe(popen(compile_cmd.c_str(), "r"));
        if (pipe) {
            char buf[256];
            while (fgets(buf, sizeof(buf), pipe.get())) compile_out += buf;
        }
        {
            int status = pclose(pipe.release());   // release → pclose мы вызываем сами
            if (status != 0) {
                std::cerr << C_RED << "[update: компиляция не удалась]" << C_RESET << std::endl;
                std::cerr << compile_out << std::endl;
                return;
            }
        }
    }

    // 5. Проверить что бинарник создан
    if (access(new_bin.c_str(), X_OK) != 0) {
        std::cerr << C_RED << "[update: бинарник не создан]" << C_RESET << std::endl;
        return;
    }

    // 6. Сохранить историю перед рестартом
    std::cout << C_YELLOW << "[update] Сохраняю историю..." << C_RESET << std::endl;
    save_history();

    // P0.2: перед подменой убеждаемся, что новый бинарь ЗАПУСКАЕТСЯ и отвечает на --version.
    // Если новый бинарь нерабочий — отказ без подмены рабочего.
    {
        std::string probe_cmd = shell_escape(new_bin) + " --version >/dev/null 2>&1";
        int probe_res = system(probe_cmd.c_str());
        if (probe_res != 0) {
            std::cerr << C_RED << "[update: новый бинарь не запускается, обновление отменено]"
                      << C_RESET << std::endl;
            return;
        }
    }

    // 7. Замена. Порядок безопасный:
    //    - старый бинарь сохраняем как .old (не удаляем — оставляем возможность отката);
    //    - бинарь подменяем атомарным mv;
    //    - исходник копируем (не mv) — исходник остаётся для диффов/бэкапа.
    std::string old_bin = cur_bin + ".old";
    std::string src_path = src_path_local;

    auto run = [](const std::string& cmd) -> int { return system(cmd.c_str()); };

    // 7a. Снести предыдущий .old (если был) и сохранить текущий бинарь как .old.
    std::string backup_cmd = "rm -f " + shell_escape(old_bin) + " && cp -a "
        + shell_escape(cur_bin) + " " + shell_escape(old_bin);
    if (run(backup_cmd) != 0) {
        std::cerr << C_RED << "[update: не удалось создать резервную копию " << old_bin
                  << "]" << C_RESET << std::endl;
        return;
    }

    // 7b. Заменить бинарь атомарно.
    std::string replace_bin_cmd = "mv " + shell_escape(new_bin) + " " + shell_escape(cur_bin)
        + " && chmod +x " + shell_escape(cur_bin);
    if (run(replace_bin_cmd) != 0) {
        std::cerr << C_RED << "[update: не удалось заменить бинарь]" << C_RESET << std::endl;
        return;
    }

    // 7c. Скопировать исходник (сначала во временный файл рядом, затем атомарный mv).
    std::string src_tmp = src_path + ".new";
    {
        std::string cp_cmd = "cp -a " + shell_escape(new_src) + " " + shell_escape(src_tmp)
            + " && mv " + shell_escape(src_tmp) + " " + shell_escape(src_path);
        if (run(cp_cmd) != 0) {
            std::cerr << C_YELLOW
                      << "[update: бинарь обновлён, но исходник не скопирован в "
                      << src_path << "]"
                      << C_RESET << std::endl;
        }
    }

    std::cout << C_GRAY << "[update: бэкап бинаря сохранён: " << old_bin
              << " (можно удалить вручную)]" << C_RESET << std::endl;

    std::cout << C_GREEN << C_BOLD << "[update] Обновление установлено! Перезапуск..." << C_RESET << std::endl;
    std::this_thread::sleep_for(std::chrono::milliseconds(500));

    // 9. exec — заменить текущий процесс
    execl(cur_bin.c_str(), cur_bin.c_str(), "--restore-session", static_cast<char*>(NULL));

    // Если execl не сработал
    std::cerr << C_RED << "[update: exec failed]" << C_RESET << std::endl;
}

void cmd_balance() {
    std::cout << C_CYAN << C_BOLD << "  === Balance ===" << C_RESET << std::endl;
    const std::string base = normalize_api_base(G.api_base);
    if (base != "https://api.302.ai" && base != "https://api.302ai.cn") {
        std::cout << C_YELLOW << "  Баланс: неподдерживаемый провайдер (" << base << ")" << C_RESET << std::endl;
        return;
    }
    const std::string key = get_api_key();
    if (key.empty()) {
        std::cout << C_RED << "  API key: не найден" << C_RESET << std::endl;
        return;
    }
    CurlPtr owner(curl_easy_init());
    CURL* curl = owner.get();
    if (!curl) {
        std::cout << C_RED << "  Ошибка инициализации curl" << C_RESET << std::endl;
        return;
    }
    std::string body, auth = "Authorization: Bearer " + key;
    struct curl_slist* headers = curl_slist_append(nullptr, auth.c_str());
    if (!headers) {
        std::cout << C_RED << "  Ошибка выделения памяти для запроса" << C_RESET << std::endl;
        return;
    }
    const std::string url = base + "/dashboard/balance";
    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, WriteCallback);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &body);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 10L);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 15L);
    curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 0L);
    CURLcode result = curl_easy_perform(curl);
    long status = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status);
    curl_slist_free_all(headers);
    if (result != CURLE_OK) {
        std::cout << C_RED << "  Ошибка сети: " << curl_easy_strerror(result) << C_RESET << std::endl;
        return;
    }
    if (status != 200) {
        std::cout << C_RED << "  Баланс недоступен: HTTP " << status << C_RESET << std::endl;
        if (status == 403)
            std::cout << C_YELLOW << "  Проверьте разрешение API-ключа на Balance в кабинете 302.AI." << C_RESET << std::endl;
        return;
    }
    try {
        auto j = json::parse(body);
        const auto& balance = j.at("data").at("balance");
        if (balance.is_string())
            std::cout << "  Баланс аккаунта: " << C_GREEN << balance.get<std::string>() << C_RESET << std::endl;
        else if (balance.is_number())
            std::cout << "  Баланс аккаунта: " << C_GREEN << balance.dump() << C_RESET << std::endl;
        else throw std::runtime_error("invalid balance");
    } catch (const std::exception&) {
        std::cout << C_RED << "  Не удалось разобрать ответ API баланса" << C_RESET << std::endl;
    }
}

void cmd_about() {
    std::cout << C_CYAN << C_BOLD << "  === Chat CLI ===" << C_RESET << std::endl;
    std::cout << "  Версия:   " << C_GREEN << APP_VERSION << C_RESET << std::endl;
    std::cout << "  Модель:   " << C_GREEN << G.model << C_RESET << std::endl;
    const ModelRouteProfile rp = model_route_profile(G.model);
    std::cout << "  Temp:     " << C_GREEN << G.temperature << C_RESET;
    if (!rp.send_temperature)
        std::cout << C_GRAY << " (не отправляется этому маршруту)";
    std::cout << C_RESET << std::endl;
    std::cout << "  Max tok:  " << C_GREEN << G.max_tokens << C_RESET;
    if (rp.omit_max_tokens)
        std::cout << C_GRAY << " (не отправляется этому маршруту)";
    else if (effective_max_tokens(G.model) != G.max_tokens)
        std::cout << C_GRAY << " (эффективно: "
                  << effective_max_tokens(G.model) << ")";
    std::cout << C_RESET << std::endl;
    std::cout << "  Reasoning:" << C_GREEN
              << (G.reasoning_effort.empty() ? " auto" : " " + G.reasoning_effort)
              << C_RESET;
    if (!rp.supports_reasoning_effort)
        std::cout << C_GRAY << " (маршрут не поддерживает)";
    else if (!G.reasoning_effort.empty() &&
             !reasoning_effort_supported(rp, G.reasoning_effort))
        std::cout << C_GRAY << " (выбранный уровень не отправляется)";
    std::cout << C_RESET << std::endl;
    std::cout << "  Autorun:  " << (G.autorun ? C_GREEN "вкл" : C_RED "выкл") << C_RESET << std::endl;
    std::cout << "  History:  " << (G.history_enabled ? C_GREEN "вкл" : C_RED "выкл") << C_RESET << std::endl;
    std::cout << "  NoRes:    " << (G.nores ? C_RED "вкл" : C_GREEN "выкл") << " (скрытие вывода bash)" << C_RESET << std::endl;
    std::cout << "  Compact:  " << (G.compact_mode ? C_GREEN "вкл" : C_RED "выкл") << C_RESET << std::endl;
    std::cout << "  FIRE:     "
              << (G.fire ? C_RED "ВКЛ 🔥 (level " + std::to_string(G.fire_level) + ")" : C_GRAY "выкл")
              << C_RESET << std::endl;
    std::cout << "  Time:     " << (G.time_prefix ? C_GREEN "вкл" : C_GRAY "выкл") << C_RESET << " (дата-время МСК в начале запроса)" << std::endl;
    std::cout << "  API base: " << C_GREEN << normalize_api_base(G.api_base) << C_RESET << std::endl;

    std::cout << "  Msgs:     " << C_GREEN << G.messages.size() << C_RESET << std::endl;
    std::cout << "  Tokens:   " << C_GREEN << G.total_prompt_tokens << C_RESET << " prompt + "
              << C_GREEN << G.total_completion_tokens << C_RESET << " completion" << std::endl;
    if (G.history_enabled) {
        std::cout << "  Session:  " << C_GREEN << G.session_name << C_RESET << std::endl;
    }
    std::cout << C_YELLOW << "  Paths:" << C_RESET << std::endl;
    std::cout << "  Config:   " << C_GRAY << CONFIG_FILE << C_RESET << std::endl;
    std::cout << "  Sessions: " << C_GRAY << SESSIONS_DIR << C_RESET << std::endl;
    std::cout << "  History:  " << C_GRAY << HISTORY_FILE << C_RESET << std::endl;
    std::cout << "  Readline: " << C_GRAY << READLINE_HIST_FILE << C_RESET << std::endl;
}

// ─────────────────────────── Сигнал / выход ──────────────────
// ── Подтверждение выхода ──
// Возвращает true, если выходить можно (подтверждено или спрашивать не нужно).
// В неинтерактивном режиме (pipe/--exec) вопрос не задаётся — скрипт не должен висеть.
static bool g_exit_confirmed = false;

static bool confirm_exit() {
    if (g_exit_confirmed) return true;
    if (!isatty(fileno(stdin))) return true;   // неинтерактивно — выходим молча

    const char* prompt = is_compact()
        ? C_YELLOW "(y/n) " C_RESET
        : C_YELLOW "[Выходите из программы? (y/n | д/н)]: " C_RESET;

    std::cout.flush(); fflush(stdout);
    char *rl = readline(prompt);
    if (!rl) {
        // EOF (Ctrl+D) или сигнал — спросить нельзя, выходим без зацикливания.
        g_exit_confirmed = true;
        std::cout << std::endl;
        return true;
    }
    std::string ans(rl); free(rl);

    // Пустой ввод = "нет" (безопаснее случайного выхода).
    bool yes = (ans == "y" || ans == "Y" || ans == "yes" || ans == "Yes" ||
                ans == "д" || ans == "Д" || ans == "да" || ans == "Да");
    if (yes) { g_exit_confirmed = true; return true; }
    return false;
}

void do_exit() {
    // Спрашиваем подтверждение; если отказались — отменяем выход.
    if (!confirm_exit()) {
        g_exit_requested = 0;
        g_stream_abort   = 0;
        g_in_streaming   = 0;
        if (!is_compact())
            std::cout << C_GRAY << "[Выход отменён]" << C_RESET << std::endl;
        return;
    }

    g_exit_requested = 1;
    spinner_stop();

    save_config();
    if (G.history_enabled) {
        std::cout << "\n" << C_YELLOW << "[Сохраняю историю...]" << C_RESET << std::endl;
        save_history();
        write_history(READLINE_HIST_FILE.c_str());
    }
    curl_global_cleanup();
    std::cout << C_YELLOW << "[Выход.]" << C_RESET << std::endl;
    exit(0);
}

// ─────────────────────────── Справка ─────────────────────────
// ─────────────────────── Список моделей ──────────────────────


// ─────────────────────────── Models cache / live /v1/models ───────────
static double json_price_to_per_mtok(const json& v); // defined near parse_models_json
static void save_models_cache(const std::vector<std::string>& models) {
    try {
        json j;
        j["updated"] = static_cast<int>(time(nullptr));
        j["models"] = models;
        if (!MODEL_PRICING_LIVE.empty()) {
            json pr = json::object();
            for (auto& kv : MODEL_PRICING_LIVE) {
                pr[kv.first] = { {"prompt", kv.second.first}, {"completion", kv.second.second} };
            }
            j["pricing"] = pr;
        }
        std::ofstream f(MODELS_CACHE_FILE);
        if (f.is_open()) f << j.dump(2);
    } catch (...) {}
}

static bool load_models_cache() {
    std::ifstream f(MODELS_CACHE_FILE);
    if (!f.is_open()) return false;
    try {
        std::string c((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        if (c.empty()) return false;
        json j = json::parse(c);
        if (!j.count("models") || !j["models"].is_array()) return false;
        std::vector<std::string> models;
        for (auto& m : j["models"]) {
            if (m.is_string()) {
                std::string id = m.get<std::string>();
                if (!id.empty()) models.push_back(id);
            } else if (m.is_object() && m.count("id") && m["id"].is_string()) {
                models.push_back(m["id"].get<std::string>());
            }
        }
        if (models.empty()) return false;
        AVAILABLE_MODELS = models;
        if (j.count("pricing") && j["pricing"].is_object()) {
            for (auto it = j["pricing"].begin(); it != j["pricing"].end(); ++it) {
                try {
                    double pp = -1, cc = -1;
                    if (it.value().is_object()) {
                        if (it.value().count("prompt")) pp = json_price_to_per_mtok(it.value()["prompt"]);
                        if (it.value().count("completion")) cc = json_price_to_per_mtok(it.value()["completion"]);
                    }
                    if (pp >= 0 && cc >= 0) MODEL_PRICING_LIVE[it.key()] = {pp, cc};
                } catch (...) {}
            }
        }
        return true;
    } catch (...) {
        return false;
    }
}

static double json_price_to_per_mtok(const json& v) {
    // Accept: 0.26 meaning $/MTok, or micro-prices; prefer explicit object fields.
    try {
        if (v.is_number()) return v.get<double>();
        if (v.is_string()) {
            // API 302.ai отдаёт строки вида "$1.000 / M tokens"
            std::string t = v.get<std::string>();
            size_t i = t.find_first_of("0123456789");
            if (i == std::string::npos) return -1.0;
            std::istringstream iss(t.substr(i));
            iss.imbue(std::locale::classic());
            double d = -1.0;
            iss >> d;
            return iss.fail() ? -1.0 : d;
        }
    } catch (...) {}
    return -1.0;
}

static void extract_pricing_from_model_obj(const json& m, const std::string& id) {
    if (id.empty() || !m.is_object()) return;
    double p = -1, c = -1;
    if (m.count("pricing") && m["pricing"].is_object()) {
        const auto& pr = m["pricing"];
        if (pr.count("prompt")) p = json_price_to_per_mtok(pr["prompt"]);
        if (pr.count("completion")) c = json_price_to_per_mtok(pr["completion"]);
        if (pr.count("input")) p = json_price_to_per_mtok(pr["input"]);
        if (pr.count("output")) c = json_price_to_per_mtok(pr["output"]);
    }
    if (m.count("price") && m["price"].is_object()) {
        // формат 302.ai: price.input_token / price.output_token (строки "$X / M tokens")
        const auto& pr = m["price"];
        if (p < 0 && pr.count("input_token")) p = json_price_to_per_mtok(pr["input_token"]);
        if (c < 0 && pr.count("output_token")) c = json_price_to_per_mtok(pr["output_token"]);
    }
    if (p < 0 && m.count("prompt_price")) p = json_price_to_per_mtok(m["prompt_price"]);
    if (c < 0 && m.count("completion_price")) c = json_price_to_per_mtok(m["completion_price"]);
    // Some APIs give price per token; if values look tiny, scale to 1M
    if (p > 0 && p < 0.0001) p *= 1000000.0;
    if (c > 0 && c < 0.0001) c *= 1000000.0;
    if (p >= 0 && c >= 0)
        MODEL_PRICING_LIVE[id] = {p, c};
}

static std::vector<std::string> parse_models_json(const std::string& body) {
    std::vector<std::string> models;
    json j = json::parse(body);
    json arr = json::array();
    if (j.is_array()) arr = j;
    else if (j.count("data") && j["data"].is_array()) arr = j["data"];
    else if (j.count("models") && j["models"].is_array()) arr = j["models"];
    for (auto& m : arr) {
        std::string id;
        if (m.is_string()) id = m.get<std::string>();
        else if (m.is_object()) {
            if (m.count("id") && m["id"].is_string()) id = m["id"].get<std::string>();
            else if (m.count("name") && m["name"].is_string()) id = m["name"].get<std::string>();
            extract_pricing_from_model_obj(m, id);
        }
        if (!id.empty()) models.push_back(id);
    }
    std::vector<std::string> uniq;
    std::unordered_set<std::string> seen;
    for (auto& id : models) {
        if (!seen.count(id)) { seen.insert(id); uniq.push_back(id); }
    }
    // C3: hard cap in-memory list to protect low-RAM hosts
    if (uniq.size() > static_cast<size_t>(MODELS_MAX_CACHE)) {
        uniq.resize(static_cast<size_t>(MODELS_MAX_CACHE));
    }
    return uniq;
}

static bool refresh_models_from_api(bool force, bool quiet = false) {
    if (force) MODEL_PRICING_LIVE.clear();
    if (!force && load_models_cache()) {
        if (!quiet)
            std::cout << C_GRAY << "[models] cache: " << AVAILABLE_MODELS.size()
                      << " models" << C_RESET << std::endl;
        return true;
    }

    std::string api_key = get_api_key();
    if (api_key.empty()) {
        if (AVAILABLE_MODELS.empty()) AVAILABLE_MODELS = DEFAULT_MODELS;
        return false;
    }

    if (!quiet)
        std::cout << C_YELLOW << "[models] GET /v1/models ..." << C_RESET << std::endl;

    CURL *curl = curl_easy_init();
    if (!curl) return false;

    std::string response_body;
    struct curl_slist *headers = nullptr;
    std::string auth = "Authorization: Bearer " + api_key;
    headers = curl_slist_append(headers, auth.c_str());
    headers = curl_slist_append(headers, "Content-Type: application/json");

    std::string models_url = normalize_api_base(G.api_base) + "/v1/models";
    curl_easy_setopt(curl, CURLOPT_URL, models_url.c_str());
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, WriteCallback);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response_body);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 20L);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 10L);
    curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);

    CURLcode res = curl_easy_perform(curl);
    long http_code = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &http_code);
    curl_slist_free_all(headers);
    curl_easy_cleanup(curl);

    if (res != CURLE_OK) {
        if (!quiet)
            std::cerr << C_RED << "[models] curl: " << curl_easy_strerror(res) << C_RESET << std::endl;
        if (AVAILABLE_MODELS.empty()) {
            if (!load_models_cache()) AVAILABLE_MODELS = DEFAULT_MODELS;
        }
        return false;
    }
    if (http_code != 200) {
        if (!quiet)
            std::cerr << C_RED << "[models] HTTP " << http_code << ": "
                      << response_body.substr(0, 200) << C_RESET << std::endl;
        if (AVAILABLE_MODELS.empty()) {
            if (!load_models_cache()) AVAILABLE_MODELS = DEFAULT_MODELS;
        }
        return false;
    }

    try {
        auto models = parse_models_json(response_body);
        if (models.empty()) {
            if (!quiet)
                std::cerr << C_RED << "[models] empty list from API" << C_RESET << std::endl;
            if (AVAILABLE_MODELS.empty()) AVAILABLE_MODELS = DEFAULT_MODELS;
            return false;
        }
        AVAILABLE_MODELS = models;
        save_models_cache(AVAILABLE_MODELS);
        if (!quiet)
            std::cout << C_GREEN << "[models] loaded: " << AVAILABLE_MODELS.size()
                      << " (cache: " << MODELS_CACHE_FILE << ")" << C_RESET << std::endl;
        return true;
    } catch (const std::exception& e) {
        if (!quiet)
            std::cerr << C_RED << "[models] parse: " << e.what() << C_RESET << std::endl;
        if (AVAILABLE_MODELS.empty()) AVAILABLE_MODELS = DEFAULT_MODELS;
        return false;
    }
}

static void print_models_list(const std::vector<std::string>& list,
                              bool show_header = true,
                              int page = 1,
                              const std::string& filter = "") {
    // /model N использует полный отфильтрованный список (не только текущую страницу)
    LAST_MODEL_VIEW = list;
    if (show_header) {
        std::cout << C_YELLOW << "\n[ models ]" << C_RESET;
        if (!filter.empty())
            std::cout << C_GRAY << " filter=\"" << filter << "\"" << C_RESET;
        std::cout << "\n";
    }
    if (list.empty()) {
        std::cout << C_GRAY << "  (пусто — смените фильтр или /models refresh)" << C_RESET << std::endl;
        return;
    }
    int page_sz = MODELS_PAGE_SIZE;
    int total = static_cast<int>(list.size());
    int pages = (total + page_sz - 1) / page_sz;
    if (pages < 1) pages = 1;
    if (page == 0) page = pages;            // 0 = последняя страница (после refresh)
    else if (page < 1) page = 1;
    if (page > pages) page = pages;
    int start = (page - 1) * page_sz;
    int end = std::min(total, start + page_sz);
    for (int i = start; i < end; ++i) {
        bool is_current = (list[i] == G.model);
        if (is_current) std::cout << C_GREEN << C_BOLD;
        else std::cout << C_CYAN;
        printf("  %3d) %s", i + 1, list[i].c_str());
        if (is_current) std::cout << "  <-- current";
        if (MODEL_PRICING_LIVE.count(list[i])) {
            auto pr = MODEL_PRICING_LIVE[list[i]];
            printf("  [$%.3g/$%.3g]", pr.first, pr.second);
        }
        std::cout << C_RESET << "\n";
    }
    std::cout << C_GRAY << "  shown: " << (end - start) << "/" << total
              << " | page " << page << "/" << pages
              << " | all_in_mem " << AVAILABLE_MODELS.size()
              << "/" << MODELS_MAX_CACHE
              << " | cache: " << MODELS_CACHE_FILE << C_RESET << std::endl;
    if (static_cast<int>(AVAILABLE_MODELS.size()) >= MODELS_MAX_CACHE)
        std::cout << C_YELLOW << "  [!] список обрезан cap=" << MODELS_MAX_CACHE
                  << " — уточните фильтр и /models refresh" << C_RESET << std::endl;
    std::cout << C_GRAY << "  выбрать: /model N  |  /model подстрока  |  /models слово1 слово2"
              << C_RESET << std::endl;
    if (pages > 1) {
        std::cout << C_GRAY << "  страницы: /models "
                  << (filter.empty() ? std::string("") : filter + " ")
                  << "p" << (page < pages ? page + 1 : 1);
        if (page > 1)
            std::cout << "  |  /models "
                      << (filter.empty() ? std::string("") : filter + " ")
                      << "p" << (page - 1);
        std::cout << "  |  /models refresh" << C_RESET << std::endl;
    }
}

[[maybe_unused]] static void print_models_list(bool show_header = true) {
    if (AVAILABLE_MODELS.empty())
        AVAILABLE_MODELS = DEFAULT_MODELS;
    print_models_list(AVAILABLE_MODELS, show_header, 1, "");
}

static void cmd_models(const std::string& arg) {
    std::string a = arg;
    while (!a.empty() && a[0] == ' ') a.erase(0, 1);
    while (!a.empty() && a.back() == ' ') a.pop_back();

    // tokens: refresh|cache|pN|filter words
    std::string filter;
    int page = 1;
    bool page_explicit = false;
    bool do_refresh = false, do_cache = false;
    {
        std::istringstream ss(a);
        std::string tok;
        while (ss >> tok) {
            std::string tl = to_lower_copy(tok);
            if (tl == "refresh" || tl == "live" || tl == "update" || tl == "force") do_refresh = true;
            else if (tl == "cache") do_cache = true;
            else if (tl.size() >= 2 && (tl[0] == 'p' || tl[0] == 'P') && std::isdigit(static_cast<unsigned char>(tl[1]))) {
                try { page = std::stoi(tl.substr(1)); page_explicit = true; } catch (...) {}
            } else if (tl == "page" || tl == "pg") {
                std::string n; if (ss >> n) { try { page = std::stoi(n); page_explicit = true; } catch (...) {} }
            } else {
                if (!filter.empty()) filter += " ";
                filter += tok;
            }
        }
    }

    if (do_refresh) {
        refresh_models_from_api(true, false);
        if (!page_explicit) page = 0;       // свежие модели в конце списка
    } else if (do_cache) {
        if (!load_models_cache()) {
            std::cout << C_YELLOW << "[models] empty cache, using defaults" << C_RESET << std::endl;
            AVAILABLE_MODELS = DEFAULT_MODELS;
        } else {
            std::cout << C_GRAY << "[models] from cache" << C_RESET << std::endl;
        }
    } else {
        if (!load_models_cache())
            refresh_models_from_api(true, false);
    }
    if (AVAILABLE_MODELS.empty())
        AVAILABLE_MODELS = DEFAULT_MODELS;

    auto list = filter_models(filter);
    print_models_list(list, true, page, filter);
}


void cmd_model_select() {
    if (AVAILABLE_MODELS.empty()) {
        if (!load_models_cache())
            refresh_models_from_api(true, false);
        if (AVAILABLE_MODELS.empty()) AVAILABLE_MODELS = DEFAULT_MODELS;
    }
    std::string filter;
    int page = 1;
    for (int step = 0; step < 8; ++step) {
        auto list = filter_models(filter);
        print_models_list(list, true, page, filter);
        std::cout << C_GRAY << "  сейчас: " << G.model << C_RESET << std::endl;
        char *rl_choice = readline(
            C_YELLOW "[N=номер | текст=фильтр | pN=страница | Enter=отмена]: " C_RESET);
        if (!rl_choice) return;
        std::string choice(rl_choice);
        free(rl_choice);
        while (!choice.empty() && (choice[0]==' '||choice[0]=='\t')) choice.erase(0,1);
        while (!choice.empty() && (choice.back()==' '||choice.back()=='\t')) choice.pop_back();
        if (choice.empty()) return;

        std::string cl = to_lower_copy(choice);
        if (cl.size() >= 2 && cl[0]=='p' && std::isdigit(static_cast<unsigned char>(cl[1]))) {
            try { page = std::stoi(cl.substr(1)); } catch (...) {}
            continue;
        }
        if (cl.rfind("page", 0) == 0) {
            try {
                auto sp = choice.find_first_of(" \t");
                if (sp != std::string::npos) page = std::stoi(choice.substr(sp + 1));
            } catch (...) {}
            continue;
        }
        bool pure_num = !choice.empty();
        for (unsigned char c : choice) if (!std::isdigit(c)) { pure_num = false; break; }
        if (pure_num) {
            std::string resolved, err;
            int rc = resolve_model_arg(choice, resolved, err);
            if (rc == 1) {
                G.model = resolved;
                save_config();
                std::cout << C_GREEN << "[Модель: " << G.model << "]" << C_RESET << std::endl;
                return;
            }
            std::cerr << C_RED << "[" << err << "]" << C_RESET << std::endl;
            continue;
        }
        std::string resolved, err;
        int rc = resolve_model_arg(choice, resolved, err);
        if (rc == 1) {
            G.model = resolved;
            save_config();
            std::cout << C_GREEN << "[Модель: " << G.model << "]" << C_RESET << std::endl;
            return;
        }
        filter = choice;
        page = 1;
        if (rc == 0)
            std::cout << C_YELLOW << "[" << err << " — показан фильтр]" << C_RESET << std::endl;
        else if (rc == 2)
            std::cout << C_YELLOW << "[" << err << "]" << C_RESET << std::endl;
    }
}

void cmd_reasoning(const std::string& arg) {
    const ModelRouteProfile p = model_route_profile(G.model);
    const std::string effort = to_lower_copy(arg);
    if (effort.empty()) {
        std::cout << C_YELLOW << "[Reasoning: "
                  << (G.reasoning_effort.empty() ? "auto" : G.reasoning_effort)
                  << "]";
        if (!p.supports_reasoning_effort)
            std::cout << C_GRAY << " (маршрут не принимает reasoning_effort)";
        else if (!G.reasoning_effort.empty() &&
                 !reasoning_effort_supported(p, G.reasoning_effort))
            std::cout << C_GRAY << " (выбранный уровень не отправляется)";
        std::cout << C_RESET << std::endl;
        return;
    }
    if (effort == "auto" || effort == "off" || effort == "default") {
        G.reasoning_effort.clear();
        save_config();
        std::cout << C_YELLOW << "[Reasoning: auto]" << C_RESET << std::endl;
        return;
    }
    if (effort != "low" && effort != "medium" && effort != "high" &&
        effort != "xhigh" && effort != "max") {
        std::cerr << C_RED << "[Уровень: low|medium|high|xhigh|max|auto]"
                  << C_RESET << std::endl;
        return;
    }
    if (!p.supports_reasoning_effort) {
        std::cerr << C_RED << "[Этот маршрут не принимает reasoning_effort]"
                  << C_RESET << std::endl;
        return;
    }
    if (!reasoning_effort_supported(p, effort)) {
        std::cerr << C_RED << "[Этот маршрут не принимает уровень: " << effort
                  << "]" << C_RESET << std::endl;
        return;
    }
    G.reasoning_effort = effort;
    save_config();
    std::cout << C_GREEN << "[Reasoning: " << effort << "]"
              << C_RESET << std::endl;
}

void print_help(bool full = false) {
    // D7: short by default, /help all for full
    if (!full) {
        std::cout << C_YELLOW
            << "Команды (кратко):\n"
            << "  /help all          — полная справка\n"
            << "  /model /models     — модель; /models claude sonnet | /model N|имя\n"
            << "  /apibase [url]     — API base (E3)\n"
            << "  /temp /maxtokens /reasoning — параметры генерации\n"
            << "  /file /img /save /load /history /clear /cls /view_sc /think /delete /retry\n"
            << "  /voice /speak /listen — голос (Termux API: STT+TTS)\n"
            << "  /autorun /nores /compact /dryrun /tokens /cost /balance\n"
            << "  /new /list /switch /rename /undo /alias /search /export\n"
            << "  /info N /dump [file]\n"
            << "  /update /about /exit\n"
            << "\nВвод: Enter/ '//' отправить | '.' пустая строка | Ctrl+C прервать запрос\n"
            << "Pipe: echo msg | sw_chat   |  sw_chat --exec  (D9 bash в pipe)\n"
            << C_RESET;
        return;
    }
    std::cout << C_YELLOW
        << "Специальные команды:\n"
        << "  /save              — сохранить историю\n"
        << "  /load              — загрузить историю\n"
        << "  /clear             — очистить историю диалога\n"
        << "  /cls               — только очистка экрана (чат продолжает работу)\n"
        << "  /view_sc on|off    — on: полный текст self-check; off: только [SC] (без арг. — статус)\n"
        << "  /think on|off      — on: показывать внутренний монолог; off: скрывать (без арг. — статус)\n"
        << "  /history [on|off]  — показать историю / вкл-выкл сохранение\n"
        << "  /delete N          — удалить сообщение N из истории\n"
        << "  /retry             — повторить последний запрос (в т.ч. если модель не ответила)\n"
        << "  /tokens            — показать использование токенов\n"
        << "  /context           — фактический контекст: промпт память/диск, размеры, хеши\n"
        << "  /model [name|N]    — N из последнего /models; имя/фильтр; без args — меню\n"
        << "  /models [слова…] [pN|page N] [refresh|cache] — AND-фильтр; затем /model N\n"
        << "  /apibase [url]     — показать/задать API base (default 302.ai)\n"
        << "  /temp [0.0-2.0]    — показать/сменить температуру\n"
        << "  /maxtokens [N]     — показать/сменить max_tokens\n"
        << "  /reasoning [ур.]   — auto|low|medium|high|xhigh|max (если маршрут поддерживает)\n"
        << "  /system            — показать системный промпт\n"
        << "  /file <path> [msg] — загрузить файл и задать вопрос\n"
        << "  /img <path> [вопрос] — приложить картинку (модель видит её напрямую)\n"
        << "  /voice             — вкл/выкл голосовой режим (инверсия)\n"
        << "  /voice on|off|in|out — вкл всё / выкл всё / только ввод / только озвучка\n"
        << "  /voice status      — показать настройки; /voice test [текст] — проверка звука\n"
        << "  /voice lang <code>|system, region <r>|none, variant <v>|none, engine <name>|default\n"
        << "  /voice stream <ALARM|MUSIC|NOTIFICATION|RING|SYSTEM|VOICE_CALL>\n"
        << "  /voice pitch <0.1..3.0>, rate <0.1..3.0>, short on|off (озвучивать 1-й абзац)\n"
        << "  (параметры TTS; распознавание речи язык берёт из настроек Android)\n"
        << "  /speak <текст>     — произнести текст вслух (termux-tts-speak)\n"
        << "  /listen            — распознать речь и отправить как сообщение\n"
        << "  /autorun           — вкл/выкл авто-выполнение bash\n"
        << "  /nores             — вкл/выкл вывод результатов bash\n"
        << "  /time on|off       — добавлять дату-время (МСК) в начало каждого запроса к модели\n"
        << "                       (модель видит дату-время; на экран ничего не выводится)\n"
        << "  /FIRE [N|on|off|blast] — тихий bash: скрыть код+вывод+bash-блок, autorun вкл\n"
        << "                       N=0..5 — уровень фильтра опасных команд (по умолчанию 3):\n"
        << "                          0 — только катастрофа (rm -rf /, mkfs, dd of=/dev)\n"
        << "                          1 — + системные каталоги, chmod/chown /, shutdown\n"
        << "                          2 — + эксфильтрация (curl/wget upload), remote-exec\n"
        << "                          3 — + секретные пути (.ssh, *key, .env) [дефолт]\n"
        << "                          4 — + подстановки $() и бэктики\n"
        << "                          5 — + whitelist (максимум паранойи)\n"
        << "                       on=вкл level 3; off=выкл (autorun тоже); blast — аварийный выход\n"
        << "  /dryrun            — вкл/выкл dry-run bash-блоков (не выполнять, только показывать)\n"
        << "  /compact           — тихий режим (plain, без подсказок/spinner)\n"
        << "  /cost [live]       — стоимость токенов ($); live — подтянуть цены API\n"
        << "  /balance           — баланс аккаунта 302.AI\n"
        << "  /update            — обновление программы (+ preview изменений)\n"
        << "  /about             — информация о программе\n"
        << "  /new [name]        — создать новую сессию\n"
        << "  /list              — список сессий\n"
        << "  /switch <name>     — переключить сессию\n"
        << "  /rename <name>     — переименовать текущую сессию\n"
        << "  /undo              — откатить последний шаг (запрос)\n"
        << "  /alias k=v         — создать/удалить/показать алиасы\n"
        << "  /search <text>     — поиск по истории\n"
        << "  /export [fmt] [f]  — экспорт диалога (md/txt/json), по умолчанию ~/tmp/dialog_export.<fmt>\n"
        << "  /info N            — показать сообщение N полностью\n"
        << "  /dump [file]       — сохранить последний вывод bash (~/tmp/last_bash.txt)\n"
        << "  /debug             — вкл/выкл дамп сырого JSON ответа API (~/tmp/api_raw.json)\n"
        << "  /help [all]        — краткая / полная справка\n"
        << "  /exit              — выход\n"
        << "\nМногострочный ввод:\n"
        << "  Пустой Enter      — отправить сообщение\n"
        << "  //                 — отправить сообщение (конец ввода)\n"
        << "  .                  — вставить пустую строку\n"
        << "\nPipe / args:\n"
        << "  sw_chat --exec ... — выполнить bash-блоки из ответа (D9)\n"
        << "  sw_chat --dry-run ... — показать, какие команды были бы выполнены (не выполнять)\n"
        << "\nВо время получения ответа:\n"
        << "  Ctrl+C             — прервать запрос\n"
        << "  bash chain N/7     — счётчик последовательных запросов к модели (D8)\n"
        << C_RESET;
}

void print_history() {
    std::cout << C_YELLOW << "[История диалога (" << G.messages.size()
              << " сообщений)]:" << C_RESET << std::endl;
    for (size_t i = 0; i < G.messages.size(); ++i) {
        std::string role = G.messages[i].value("role", std::string("?"));
        std::string cont;
        if (G.messages[i].count("content") && G.messages[i]["content"].is_string())
            cont = G.messages[i]["content"].get<std::string>();
        else if (G.messages[i].count("content"))
            cont = G.messages[i]["content"].dump();
        if (cont.size() > 120) cont = cont.substr(0, 120) + "...";
        if (role == "system")
            std::cout << C_MAGENTA << "[" << i << "] system: "    << C_RESET << cont << "\n";
        else if (role == "user")
            std::cout << C_GREEN   << "[" << i << "] user: "      << C_RESET << cont << "\n";
        else if (role == "assistant")
            std::cout << C_CYAN    << "[" << i << "] assistant: " << C_RESET << cont << "\n";
        else
            std::cout << C_YELLOW  << "[" << i << "] " << role << ": " << C_RESET << cont << "\n";
    }
}

// /info N — показать сообщение N полностью (в отличие от /history)
void cmd_info(const std::string& arg) {
    if (arg.empty()) {
        std::cerr << C_RED << "[Использование: /info N]" << C_RESET << std::endl;
        return;
    }
    try {
        int idx = std::stoi(arg);
        if (idx < 0 || idx >= static_cast<int>(G.messages.size())) {
            std::cerr << C_RED << "[Неверный индекс: " << idx
                      << " (всего " << G.messages.size() << ")]" << C_RESET << std::endl;
            return;
        }
        std::string role = G.messages[idx].value("role", std::string("?"));
        std::string cont;
        if (G.messages[idx].count("content") && G.messages[idx]["content"].is_string())
            cont = G.messages[idx]["content"].get<std::string>();
        else if (G.messages[idx].count("content"))
            cont = G.messages[idx]["content"].dump();
        const char* col = (role == "system")    ? C_MAGENTA
                        : (role == "user")      ? C_GREEN
                        : (role == "assistant") ? C_CYAN
                                                : C_YELLOW;
        std::cout << col << "[" << idx << "] " << role
                  << " (" << cont.size() << " байт):" << C_RESET << "\n";
        render_markdown(cont);
        std::cout << std::endl;
    } catch (...) {
        std::cerr << C_RED << "[Использование: /info N]" << C_RESET << std::endl;
    }
}

// /dump [файл] — сохранить последний вывод bash
void cmd_dump(const std::string& arg) {
    if (g_last_bash_result.empty() && g_last_bash_code.empty()) {
        std::cout << C_GRAY << "[Нет сохранённого bash-вывода для дампа]" << C_RESET << std::endl;
        return;
    }
    std::string file = arg;
    if (file.empty())
        file = get_home_dir() + "/tmp/last_bash.txt";
    if (!file.empty() && file[0] == '~')
        file = get_home_dir() + file.substr(1);
    std::ofstream f(file);
    if (!f.is_open()) {
        std::cerr << C_RED << "[Не удалось открыть " << file << "]" << C_RESET << std::endl;
        return;
    }
    f << "# command:\n" << g_last_bash_code << "\n\n# output:\n" << g_last_bash_result;
    std::cout << C_GREEN << "[Дамп сохранён: " << file << " ("
              << g_last_bash_result.size() << " байт)]" << C_RESET << std::endl;
}

void print_tokens() {
    std::cout << C_MAGENTA
              << "[Токены — промпт: " << G.total_prompt_tokens
              << ", ответы: "         << G.total_completion_tokens
              << ", итого: "          << (G.total_prompt_tokens + G.total_completion_tokens)
              << "]" << C_RESET << std::endl;
}

// ── /context : фактический контекст, который уйдёт модели ──────
// Показывает не предполагаемое, а реальное состояние: что в G.messages,
// совпадает ли промпт в памяти с файлом на диске, сколько байт/токенов.
static std::string ctx_hash(const std::string& s) {
    unsigned long h = 5381;
    for (size_t i = 0; i < s.size(); ++i)
        h = ((h << 5) + h) + static_cast<unsigned char>(s[i]);
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%08lx", h & 0xffffffffUL);
    return std::string(buf);
}

void print_context() {
    std::cout << C_MAGENTA << "\n  Фактический контекст" << C_RESET << "\n";
    std::cout << C_GRAY << "  ────────────────────────────────" << C_RESET << "\n";

    // системный промпт: память vs диск
    std::string sp_disk;
    {
        std::ifstream f(SYSTEM_PROMPT_FILE);
        if (f.is_open()) sp_disk.assign((std::istreambuf_iterator<char>(f)),
                                         std::istreambuf_iterator<char>());
    }
    std::cout << C_MAGENTA << "  Промпт в памяти: " << C_RESET
              << G.sys_prompt.size() << " б, хеш " << ctx_hash(G.sys_prompt) << "\n";
    std::cout << C_MAGENTA << "  Промпт на диске: " << C_RESET
              << sp_disk.size() << " б, хеш " << ctx_hash(sp_disk);
    if (sp_disk.empty())
        std::cout << " " << C_RED << "(файл не прочитан)" << C_RESET;
    else if (sp_disk != G.sys_prompt)
        std::cout << " " << C_YELLOW << "(ОТЛИЧАЕТСЯ — /clear перечитает)" << C_RESET;
    else
        std::cout << " " << C_GREEN << "(совпадает)" << C_RESET;
    std::cout << "\n";
    std::cout << C_GRAY << "  Файл: " << SYSTEM_PROMPT_FILE << C_RESET << "\n";

    // разбивка сообщений по ролям
    size_t n_sys=0, n_user=0, n_asst=0, n_other=0;
    size_t b_sys=0, b_user=0, b_asst=0, b_other=0;
    for (size_t i = 0; i < G.messages.size(); ++i) {
        std::string role = G.messages[i].value("role", std::string());
        size_t b = 0;
        if (G.messages[i].count("content") && G.messages[i]["content"].is_string())
            b = G.messages[i]["content"].get<std::string>().size();
        else if (G.messages[i].count("content"))
            b = G.messages[i]["content"].dump().size();
        if      (role=="system")    { ++n_sys;   b_sys   += b; }
        else if (role=="user")      { ++n_user;  b_user  += b; }
        else if (role=="assistant") { ++n_asst;  b_asst  += b; }
        else                        { ++n_other; b_other += b; }
    }
    std::cout << C_MAGENTA << "  Сообщений: " << C_RESET << G.messages.size()
              << "  (system " << n_sys << ", user " << n_user
              << ", assistant " << n_asst;
    if (n_other) std::cout << ", прочее " << n_other;
    std::cout << ")\n";
    std::cout << C_MAGENTA << "  Байт: " << C_RESET
              << "system " << b_sys << ", user " << b_user << ", assistant " << b_asst;
    if (n_other) std::cout << ", прочее " << b_other;
    std::cout << "; всего " << (b_sys + b_user + b_asst + b_other) << "\n";

    std::cout << C_MAGENTA << "  Лимит сообщений: " << C_RESET << MAX_MESSAGES;
    if (static_cast<int>(G.messages.size()) >= MAX_MESSAGES)
        std::cout << " " << C_YELLOW << "(на пределе — будет обрезка)" << C_RESET;
    std::cout << "\n";

    std::cout << C_MAGENTA << "  Оценка токенов: " << C_RESET << "~"
              << approx_tokens_messages() << "  (chars/4+6/msg)\n";

    const ModelRouteProfile rp = model_route_profile(G.model);
    std::cout << C_MAGENTA << "  При отправке: " << C_RESET;
    if (G.time_prefix) std::cout << "префикс даты-времени МСК; ";
    std::cout << "model " << G.model << ", ";
    if (rp.send_temperature)
        std::cout << "temp " << G.temperature << ", ";
    else
        std::cout << "temp не отправляется, ";
    if (rp.omit_max_tokens)
        std::cout << "max_tokens не отправляется";
    else
        std::cout << "max_tokens " << effective_max_tokens(G.model);
    std::cout << ", reasoning "
              << (reasoning_effort_supported(rp, G.reasoning_effort)
                    ? G.reasoning_effort : std::string("auto/не отправляется"))
              << "\n";

    std::cout << C_MAGENTA << "  API: " << C_RESET
              << normalize_api_base(G.api_base) << "\n";
    std::cout << C_GRAY << "  (содержимое не дублируется; для текста: /history, /system)"
              << C_RESET << "\n";
}


void cmd_delete(const std::string &arg) {
    if (arg.empty()) {
        std::cerr << C_RED << "[Использование: /delete N]" << C_RESET << std::endl;
        return;
    }
    try {
        int idx = std::stoi(arg);
        if (idx < 0 || idx >= static_cast<int>(G.messages.size())) {
            std::cerr << C_RED << "[Неверный индекс: " << idx << "]" << C_RESET << std::endl;
            return;
        }
        if (G.messages[idx].value("role", "") == "system") {
            std::cerr << C_RED << "[Нельзя удалить системный промпт]" << C_RESET << std::endl;
            return;
        }
        G.messages.erase(G.messages.begin() + idx);
        std::cout << C_YELLOW << "[Сообщение " << idx << " удалено]" << C_RESET << std::endl;
    } catch (...) {
        std::cerr << C_RED << "[Использование: /delete N]" << C_RESET << std::endl;
    }
}

// ─────────────────────────── /file ───────────────────────────
void cmd_file(const std::string &arg) {
    if (arg.empty()) {
        std::cerr << C_RED << "[Использование: /file <путь> [вопрос]]" << C_RESET << std::endl;
        return;
    }
    // Разделяем путь и опциональный вопрос
    std::string path, question;
    // Если путь в кавычках
    if (arg[0] == '"' || arg[0] == '\'') {
        char quote = arg[0];
        size_t end = arg.find(quote, 1);
        if (end != std::string::npos) {
            path = arg.substr(1, end - 1);
            if (end + 2 < arg.size()) question = arg.substr(end + 2);
        } else {
            path = arg.substr(1);
        }
    } else {
        size_t sp = arg.find(' ');
        if (sp != std::string::npos) {
            path = arg.substr(0, sp);
            question = arg.substr(sp + 1);
        } else {
            path = arg;
        }
    }
    // Раскрываем ~ в начале пути
    if (!path.empty() && path[0] == '~') {
        path = get_home_dir() + path.substr(1);
    }
    struct stat st{};
    if (stat(path.c_str(), &st) != 0) {
        std::cerr << C_RED << "[Не удалось открыть файл: " << path << "]" << C_RESET << std::endl;
        return;
    }
    if (!S_ISREG(st.st_mode)) {
        std::cerr << C_RED << "[Не обычный файл: " << path << "]" << C_RESET << std::endl;
        return;
    }
    if (st.st_size > static_cast<off_t>(MAX_FILE_BYTES)) {
        std::cerr << C_RED << "[Файл слишком большой: " << st.st_size
                  << " байт (лимит " << MAX_FILE_BYTES << ")]" << C_RESET << std::endl;
        return;
    }
    std::ifstream f(path);
    if (!f.is_open()) {
        std::cerr << C_RED << "[Не удалось открыть файл: " << path << "]" << C_RESET << std::endl;
        return;
    }
    std::string content((std::istreambuf_iterator<char>(f)),
                         std::istreambuf_iterator<char>());
    if (content.empty()) {
        std::cerr << C_RED << "[Файл пуст: " << path << "]" << C_RESET << std::endl;
        return;
    }
    if (content.size() > static_cast<size_t>(MAX_FILE_BYTES)) {
        content = content.substr(0, static_cast<size_t>(MAX_FILE_BYTES));
        size_t cut = content.size();
        while (cut > 0 && (content[cut-1] & 0xC0) == 0x80) --cut;
        content.resize(cut);
        content += "\n[...файл обрезан по лимиту " + std::to_string(MAX_FILE_BYTES) + " байт...]";
        std::cout << C_YELLOW << "[Файл обрезан до " << MAX_FILE_BYTES << " байт]" << C_RESET << std::endl;
    }
    // Определяем расширение для подсветки
    std::string ext;
    size_t dot = path.rfind('.');
    if (dot != std::string::npos) ext = path.substr(dot + 1);
    // Формируем сообщение
    std::string msg = "Файл `" + path + "` (" + std::to_string(content.size()) + " байт):\n```" + ext + "\n" + content;
    // Закрываем блок кода если нет завершающего newline
    if (!msg.empty() && msg.back() != '\n') msg += "\n";
    msg += "```";
    if (!question.empty()) {
        msg += "\n\n" + question;
    }
    std::cout << C_YELLOW << "[Файл загружен: " << path << " ("
              << content.size() << " байт)]" << C_RESET << std::endl;
    push_undo_snapshot();
    G.messages.push_back({{"role", "user"}, {"content", msg}});
    // Делаем запрос к API
    size_t msgs_before = G.messages.size() - 1;
    bool aborted = false;
    std::string response = do_api_request(aborted);
    if (g_exit_requested) do_exit();
    process_response(response, aborted, msgs_before);
}


// ─────────────────────────── /img ───────────────────────────
void cmd_img(const std::string& arg) {
    if (arg.empty()) {
        std::cerr << C_RED << "[Использование: /img <путь> [вопрос]]" << C_RESET << std::endl;
        return;
    }
    std::string path, question;
    if (arg[0] == '"' || arg[0] == '\'') {
        char quote = arg[0];
        size_t end = arg.find(quote, 1);
        if (end != std::string::npos) {
            path = arg.substr(1, end - 1);
            if (end + 1 < arg.size()) question = arg.substr(end + 1);
        } else {
            path = arg.substr(1);
        }
    } else {
        size_t sp = arg.find(' ');
        if (sp != std::string::npos) {
            path = arg.substr(0, sp);
            question = arg.substr(sp + 1);
        } else {
            path = arg;
        }
    }
    while (!question.empty() && (question[0] == ' ' || question[0] == '\t')) question.erase(0, 1);
    if (!path.empty() && path[0] == '~') path = get_home_dir() + path.substr(1);
    {
        char rpbuf[4096];
        if (realpath(path.c_str(), rpbuf)) path = rpbuf;
    }
    std::string err;
    std::string url = image_to_data_url(path, &err);
    if (url.empty()) {
        std::cerr << C_RED << "[Не удалось приложить картинку: "
                  << (err.empty() ? path : err) << "]" << C_RESET << std::endl;
        return;
    }
    std::string q = question.empty()
        ? std::string("Опиши изображение: что на нём, детали, весь видимый текст.")
        : question;
    push_undo_snapshot();
    json um;
    um["role"] = "user";
    um["content"] = q;
    um["images"] = json::array({path});
    G.messages.push_back(um);
    std::cout << C_YELLOW << "[Картинка приложена: " << path
              << " (" << url.size() << " байт data-url)]" << C_RESET << std::endl;
    size_t msgs_before = G.messages.size() - 1;
    bool aborted = false;
    std::string response = do_api_request(aborted);
    if (g_exit_requested) do_exit();
    process_response(response, aborted, msgs_before);
}

// ─────────────────────────── /cost ───────────────────────────
struct ModelPricing {
    const char* model_prefix;
    double prompt_per_mtok;     // $ per 1M prompt tokens
    double completion_per_mtok; // $ per 1M completion tokens
};

static const ModelPricing KNOWN_PRICING[] = {
    {"anthropic/claude-opus-4.8",       5.0,   25.0},
    {"anthropic/claude-sonnet-4.6",     3.0,   15.0},
    {"anthropic/claude-haiku",          1.0,    5.0},
    {"openai/gpt-5",                    2.5,   15.0},
    {"openai/gpt-4.1",                  2.0,    8.0},
    {"openai/gpt-4.1-mini",             0.4,    1.6},
    {"openai/gpt-4.1-nano",             0.1,    0.4},
    {"openai/o3",                       2.0,    8.0},
    {"openai/o4-mini",                  1.1,    4.4},
    {"google/gemini-2.5-pro",           1.25,  10.0},
    {"google/gemini-2.5-flash",         0.3,    2.5},
    {"google/gemini-3",                 2.0,   12.0},
    {"x-ai/grok-4",                     3.0,   15.0},
    {"x-ai/grok-3",                     3.0,   15.0},
    {"x-ai/grok-3-mini",                0.3,    0.5},
    {"deepseek/deepseek-r1",            0.7,    2.5},
    {"deepseek/deepseek-chat",          0.26,  0.38},
    {"deepseek-chat",                   0.26,  0.38},
    {"deepseek-reasoner",               0.55,  2.19},
    {"deepseek/deepseek-v4-pro",        0.435, 0.87},
    {"qwen/qwen3",                      0.39,  2.34},
    {"meta-llama/llama-4",              0.15,   0.6},
    {"minimax/minimax-m2.7",            0.3,    1.2},
    {"xiaomi/mimo-v2-pro",              1.0,    3.0},
    {"~google/gemini-pro-latest",       1.05,   2.0},
    {"~anthropic/claude-sonnet-latest", 1.0,    3.0},
    {"qwen/qwen3.6-max-preview",        1.04,  6.24},
    {nullptr, 0, 0}
};

void print_cost(bool live = false) {
    if (live) {
        std::cout << C_YELLOW << "[cost] refresh models/pricing from API..." << C_RESET << std::endl;
        auto pricing_backup = MODEL_PRICING_LIVE;
        refresh_models_from_api(true, false);
        if (MODEL_PRICING_LIVE.empty())
            MODEL_PRICING_LIVE = pricing_backup; // сеть упала — восстановить прежние цены
    } else if (MODEL_PRICING_LIVE.empty()) {
        load_models_cache(); // may fill pricing from cache
    }

    double p_price = 0, c_price = 0;
    bool found = false;
    std::string price_src;

    // 1) live map exact / substring
    if (MODEL_PRICING_LIVE.count(G.model)) {
        p_price = MODEL_PRICING_LIVE[G.model].first;
        c_price = MODEL_PRICING_LIVE[G.model].second;
        found = true;
        price_src = "api/cache";
    } else {
        for (auto& kv : MODEL_PRICING_LIVE) {
            if (G.model.find(kv.first) != std::string::npos || kv.first.find(G.model) != std::string::npos) {
                p_price = kv.second.first; c_price = kv.second.second;
                found = true; price_src = "api/cache~" + kv.first;
                break;
            }
        }
    }
    // 2) static table
    if (!found) {
        for (int i = 0; KNOWN_PRICING[i].model_prefix != nullptr; ++i) {
            if (G.model.find(KNOWN_PRICING[i].model_prefix) == 0 ||
                std::string(KNOWN_PRICING[i].model_prefix).find(G.model) != std::string::npos ||
                G.model == KNOWN_PRICING[i].model_prefix) {
                p_price = KNOWN_PRICING[i].prompt_per_mtok;
                c_price = KNOWN_PRICING[i].completion_per_mtok;
                found = true;
                price_src = "builtin";
                break;
            }
        }
    }

    double prompt_cost = (G.total_prompt_tokens / 1000000.0) * p_price;
    double completion_cost = (G.total_completion_tokens / 1000000.0) * c_price;
    double total_cost = prompt_cost + completion_cost;
    int total_tokens = G.total_prompt_tokens + G.total_completion_tokens;
    size_t est_now = approx_tokens_messages();

    std::cout << C_MAGENTA << "\n  Использование токенов" << C_RESET << "\n";
    std::cout << C_GRAY << "  ────────────────────────────────" << C_RESET << "\n";
    std::cout << C_MAGENTA << "  Модель:\t" << C_RESET << G.model << "\n";
    std::cout << C_MAGENTA << "  API:\t\t" << C_RESET << normalize_api_base(G.api_base) << "\n";
    std::cout << C_MAGENTA << "  Промпт:\t" << C_RESET << G.total_prompt_tokens << " токенов\n";
    std::cout << C_MAGENTA << "  Ответы:\t" << C_RESET << G.total_completion_tokens << " токенов\n";
    std::cout << C_MAGENTA << "  Всего:\t" << C_RESET << total_tokens << " токенов\n";
    std::cout << C_MAGENTA << "  Контекст:~\t" << C_RESET << est_now << " tok (est chars/4)\n";
    if (found) {
        std::cout << C_GRAY << "  ────────────────────────────────" << C_RESET << "\n";
        printf("  Промпт:\t$%.4f\n", prompt_cost);
        printf("  Ответы:\t$%.4f\n", completion_cost);
        printf("  Итого:\t$%.4f\n", total_cost);
        printf("  ($%.4g/$%.4g за 1M токенов, src=%s)\n", p_price, c_price, price_src.c_str());
    } else {
        std::cout << C_GRAY << "\n  Цены для модели не найдены. Попробуйте: /cost live" << C_RESET << "\n";
    }
    std::cout << std::endl;
}

// ─────────────────────────── Ввод пользователя ───────────────
static std::string g_rl_prefill;
// FIX(BUG2): если STT несколько раз подряд дал пустой результат
// (типичный случай: движок распознавания не установлен —
//  logcat onError(13)==ERROR_LANGUAGE_UNAVAILABLE), предупреждаем
// и авто-выключаем voice_in, чтобы не мучить пользователя.
static int   g_stt_empty_streak = 0;
static bool  g_stt_unavailable_notified = false;
static const int STT_EMPTY_LIMIT = 3;
static int voice_prefill_hook() {
    if (!g_rl_prefill.empty()) rl_insert_text(g_rl_prefill.c_str());
    return 0;
}



// ── Автопробуждение от субагентов (readline event hook) ─────────────────
static bool subagent_meta_read(const std::string& dir, json& meta);
static bool subagent_pid_alive(long pid);

static bool g_sub_wake_seen  = false;
static bool g_sub_wake_ready = false;
static long long g_sub_wake_last_ms = 0;

static long long sub_wake_now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (long long)ts.tv_sec * 1000LL + ts.tv_nsec / 1000000LL;
}

// Вызывается readline, пока ждём ввод. Буфер пользователя НЕ трогает.
// Готов ли отчёт субагента к выдаче (без побочных эффектов; для Termux-ветки).
static bool subagent_has_ready_report() {
    if (g_subagent_self_id.empty()) return false;
    DIR* d = opendir(SUBAGENTS_ROOT.c_str());
    if (!d) return false;
    bool ready = false;
    struct dirent* e;
    while ((e = readdir(d))) {
        if (e->d_name[0] == '.') continue;
        json meta;
        if (!subagent_meta_read(SUBAGENTS_ROOT + "/" + e->d_name, meta)) continue;
        if (meta.value("parent_id", std::string()) != g_subagent_self_id) continue;
        if (meta.value("delivered", false)) continue;
        std::string st = meta.value("status", std::string());
        if (st == "running" && subagent_pid_alive(meta.value("pid", 0L))) continue;
        ready = true;
        break;
    }
    closedir(d);
    return ready;
}

static int subagent_reports_hook() {
    if (g_subagent_self_id.empty() || g_sub_wake_ready) return 0;
    bool typing = (rl_line_buffer && rl_line_buffer[0] != '\0');
    if (g_sub_wake_seen && typing) return 0;

    if (!g_sub_wake_seen) {
        long long now = sub_wake_now_ms();
        if (now - g_sub_wake_last_ms < 500) return 0;
        g_sub_wake_last_ms = now;
        bool ready = false;
        DIR* d = opendir(SUBAGENTS_ROOT.c_str());
        if (d) {
            struct dirent* e;
            while ((e = readdir(d))) {
                if (e->d_name[0] == '.') continue;
                json meta;
                if (!subagent_meta_read(SUBAGENTS_ROOT + "/" + e->d_name, meta)) continue;
                if (meta.value("parent_id", std::string()) != g_subagent_self_id) continue;
                if (meta.value("delivered", false)) continue;
                std::string st = meta.value("status", std::string());
                if (st == "running" && subagent_pid_alive(meta.value("pid", 0L))) continue;
                ready = true;
                break;
            }
            closedir(d);
        }
        if (!ready) return 0;
        g_sub_wake_seen = true;
    }

    if (typing) return 0;
    g_sub_wake_ready = true;
    rl_save_prompt();
    std::fputs("\n[субагент завершил работу — беру отчёт в работу]\n", stdout);
    std::fflush(stdout);
    rl_restore_prompt();
    rl_redisplay();
    rl_done = 1;
    return 0;
}

static bool get_user_input(std::string &out) {
    std::string result;
    bool first_line = true;
    g_sub_wake_seen  = false;
    g_sub_wake_ready = false;
    // bool multiline = false; // БАГ 7: переменная объявлялась но нигде не читалась
    int  line_num   = 1;

    while (true) {
        if (g_exit_requested) return false;

        std::string prompt = first_line
            ? build_prompt()
            : ("\001" C_GREEN "\002" + std::to_string(line_num) + "\xe2\x80\xa6 \001" C_INPUT "\002");

        // Голосовой ввод: распознаём речь → подставляем текст в readline
        // (можно отредактировать или сразу нажать Enter).
        if (first_line && G.voice_in && have_termux_api("termux-speech-to-text")) {
            std::cout << C_YELLOW << "[voice: слушаю... (Ctrl+C — отмена)]" << C_RESET << std::endl;
            std::cout.flush();
            std::string rec = voice_recognize();
            if (rec.empty()) {
                ++g_stt_empty_streak;
                if (g_stt_empty_streak >= STT_EMPTY_LIMIT && !g_stt_unavailable_notified) {
                    std::cout << C_RED << "[voice: STT-движок, похоже, недоступен на устройстве "
                              << "(" << g_stt_empty_streak << " пустых подряд). "
                              << "Выключаю voice_in (/voice на — включить обратно)]" << C_RESET << std::endl;
                    G.voice_in = false;
                    save_config();
                    g_stt_unavailable_notified = true;
                } else {
                    std::cout << C_GRAY << "[voice: ничего не распознано]"
                              << (g_stt_empty_streak > 1
                                      ? " (" + std::to_string(g_stt_empty_streak) + "/"
                                            + std::to_string(STT_EMPTY_LIMIT) + ")"
                                      : std::string())
                              << C_RESET << std::endl;
                }
            } else {
                g_stt_empty_streak = 0;
                std::cout << C_CYAN << "[voice]: " << rec << C_RESET << std::endl;
                g_rl_prefill = rec;
            }
        }

        std::cout.flush(); fflush(stdout); // Сброс буферов перед readline
        // FIX(19.12, Termux): readline 8.3.6 в Termux с rl_event_hook портит ввод
        // кириллицы (символ + \x08). Там хук не ставим; готовые отчёты проверяем
        // до readline (по пустому Enter или следующему заходу в prompt).
        if (first_line && is_termux_env() && subagent_has_ready_report()) {
            g_sub_wake_ready = true;
            std::fputs("\n[субагент завершил работу — беру отчёт в работу]\n", stdout);
            std::fflush(stdout);
            out.clear();
            return true;
        }
        rl_startup_hook = voice_prefill_hook;
        if (is_termux_env()) rl_event_hook = nullptr;
        else                 rl_event_hook = subagent_reports_hook;
        char *line = readline(prompt.c_str());
        rl_event_hook = nullptr;
        std::cout << C_RESET;  // сброс цвета ввода пользователя
        rl_startup_hook = nullptr;
        g_rl_prefill.clear();

        if (!line) {
            // EOF (Ctrl+D)
            if (!result.empty()) {
                out = result;
                if (G.history_enabled) add_history(history_oneline(result).c_str());
                return true;
            }
            return false;
        }

        std::string sline = sanitize_utf8(std::string(line));
        if (line) free(line);

        // "//" — завершение многострочного ввода
        if (sline == "//") {
            if (result.empty()) {
                std::cout << C_GRAY
                          << "[Нет текста для отправки]"
                          << C_RESET << std::endl;
                first_line = true;
                line_num   = 1;
                result.clear();
                continue;
            }
            break;
        }

        if (first_line) {
            if (sline.empty()) {
                // Пустая строка на первой позиции — пустой ввод
                out = "";
                return true;
            }
            // Первая непустая строка — добавляем и переходим в многострочный режим
            result = sline;
            first_line = false;
            line_num   = 2;
            if (!is_compact()) {
            std::cout << C_GRAY
                      << "[Многострочный режим: пустой Enter — отправить, '.' — пустая строка, '//' — отправить]"
                      << C_RESET << std::endl;
            }
        } else {
            // Пустая строка в многострочном режиме — отправляем
            if (sline.empty()) {
                break;
            }
            // Одиночная точка — вставить пустую строку
            if (sline == ".") {
                result += "\n";
            } else {
                result += "\n";
                result += sline;
            }
            line_num++;
        }
    }

    if (!result.empty()) {
        if (G.history_enabled) {
            add_history(history_oneline(result).c_str());
        }
    }

    out = result;
    return true;
}

// ─────────────────────────── Команды ─────────────────────────
static bool match_command(const std::string &s, const std::string &cmd) {
    if (s.size() < cmd.size()) return false;
    if (s.substr(0, cmd.size()) != cmd) return false;
    if (s.size() == cmd.size()) return true;
    return s[cmd.size()] == ' ';
}

static std::string command_arg(const std::string &s, const std::string &cmd) {
    if (s.size() <= cmd.size() + 1) return "";
    return s.substr(cmd.size() + 1);
}

// ─────────────────────────── /voice ──────────────────────────
static void cmd_voice(const std::string& arg) {
    std::string a = arg;
    while (!a.empty() && a[0]==' ') a.erase(0,1);
    while (!a.empty() && a.back()==' ') a.pop_back();
    std::vector<std::string> tok;
    { std::istringstream ss(a); std::string t; while (ss >> t) tok.push_back(t); }

    auto val = [&]() -> std::string {
        std::string v;
        for (size_t i=1;i<tok.size();++i) { if (!v.empty()) v+=" "; v+=tok[i]; }
        return v;
    };
    auto show_status = [&]() {
        std::string lang = G.voice_lang.empty() ? std::string("(system)") : G.voice_lang;
        std::string eng  = G.voice_engine.empty() ? std::string("(default)") : G.voice_engine;
        char b[64];
        std::cout << C_GREEN << "[voice: ввод " << (G.voice_in?"ON":"off")
                  << ", вывод " << (G.voice_out?"ON":"off") << "]" << C_RESET;
        std::cout << C_GRAY << " lang=" << lang;
        if (!G.voice_region.empty())  std::cout << " region=" << G.voice_region;
        if (!G.voice_variant.empty()) std::cout << " variant=" << G.voice_variant;
        snprintf(b, sizeof(b), " pitch=%.2f", G.voice_pitch); std::cout << b;
        snprintf(b, sizeof(b), " rate=%.2f",  G.voice_rate);  std::cout << b;
        std::cout << " stream=" << G.voice_stream
                  << " engine=" << eng
                  << " short=" << (G.voice_short?"on":"off")
                  << C_RESET << std::endl;
    };

    if (tok.empty()) {
        bool on = !(G.voice_in || G.voice_out);
        G.voice_in = on; G.voice_out = on;
        save_config();
        std::cout << C_GREEN << "[voice: ввод " << (G.voice_in?"ON":"off")
                  << ", вывод " << (G.voice_out?"ON":"off") << "]" << C_RESET << std::endl;
        return;
    }
    const std::string k = tok[0];
    if (k=="on")  { G.voice_in=true;  G.voice_out=true;  save_config();
                    g_stt_empty_streak = 0; g_stt_unavailable_notified = false;
                    std::cout<<"[voice: ON]"<<std::endl;  return; }
    if (k=="off") { G.voice_in=false; G.voice_out=false; save_config(); std::cout<<"[voice: off]"<<std::endl; return; }
    if (k=="in")  { G.voice_in=true;  G.voice_out=false; save_config();
                    g_stt_empty_streak = 0; g_stt_unavailable_notified = false;
                    std::cout<<"[voice: только ввод]"<<std::endl;  return; }
    if (k=="out") { G.voice_in=false; G.voice_out=true;  save_config(); std::cout<<"[voice: только озвучка]"<<std::endl; return; }
    if (k=="status") { show_status(); return; }
    if (k=="test") {
        std::string v = val(); if (v.empty()) v = "Это тест голосового вывода.";
        voice_speak(v);
        std::cout << "[voice test: " << v << "]" << std::endl;
        return;
    }
    if (k=="lang") {
        std::string v = val();
        if (v.empty()) { std::cout << "[lang: " << (G.voice_lang.empty()?"(system)":G.voice_lang) << "]" << std::endl; return; }
        if (v=="system"||v=="auto"||v=="-") G.voice_lang.clear(); else G.voice_lang=v;
        save_config(); std::cout << "[voice lang: " << (G.voice_lang.empty()?"(system)":G.voice_lang) << "]" << std::endl; return;
    }
    if (k=="region") {
        std::string v = val();
        if (v.empty()) { std::cout << "[region: " << (G.voice_region.empty()?"(none)":G.voice_region) << "]" << std::endl; return; }
        if (v=="none"||v=="-") G.voice_region.clear(); else G.voice_region=v;
        save_config(); std::cout << "[voice region: " << (G.voice_region.empty()?"(none)":G.voice_region) << "]" << std::endl; return;
    }
    if (k=="variant") {
        std::string v = val();
        if (v.empty()) { std::cout << "[variant: " << (G.voice_variant.empty()?"(none)":G.voice_variant) << "]" << std::endl; return; }
        if (v=="none"||v=="-") G.voice_variant.clear(); else G.voice_variant=v;
        save_config(); std::cout << "[voice variant: " << (G.voice_variant.empty()?"(none)":G.voice_variant) << "]" << std::endl; return;
    }
    if (k=="engine") {
        std::string v = val();
        if (v.empty()) { std::cout << "[engine: " << (G.voice_engine.empty()?"(default)":G.voice_engine) << "]" << std::endl; return; }
        if (v=="default"||v=="-") G.voice_engine.clear(); else G.voice_engine=v;
        save_config(); std::cout << "[voice engine: " << (G.voice_engine.empty()?"(default)":G.voice_engine) << "]" << std::endl; return;
    }
    if (k=="pitch") {
        std::string v = val();
        if (v.empty()) { printf("[pitch: %.2f]\n", G.voice_pitch); return; }
        try { double d=std::stod(v);
            if (d<0.1||d>3.0) { std::cout<<C_RED<<"[pitch: диапазон 0.1..3.0]"<<C_RESET<<std::endl; return; }
            G.voice_pitch=d; save_config(); printf("[voice pitch: %.2f]\n", G.voice_pitch);
        } catch(...) { std::cout<<C_RED<<"[pitch: неверное число]"<<C_RESET<<std::endl; }
        return;
    }
    if (k=="rate") {
        std::string v = val();
        if (v.empty()) { printf("[rate: %.2f]\n", G.voice_rate); return; }
        try { double d=std::stod(v);
            if (d<0.1||d>3.0) { std::cout<<C_RED<<"[rate: диапазон 0.1..3.0]"<<C_RESET<<std::endl; return; }
            G.voice_rate=d; save_config(); printf("[voice rate: %.2f]\n", G.voice_rate);
        } catch(...) { std::cout<<C_RED<<"[rate: неверное число]"<<C_RESET<<std::endl; }
        return;
    }
    if (k=="stream") {
        std::string v = val();
        if (v.empty()) { std::cout << "[stream: " << G.voice_stream << "]" << std::endl; return; }
        std::string V=v; for (auto& c:V) c=static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        const char* ok[]={"ALARM","MUSIC","NOTIFICATION","RING","SYSTEM","VOICE_CALL",nullptr};
        bool good=false; for (int i=0; ok[i]; ++i) if (V==ok[i]) { good=true; break; }
        if (!good) { std::cout<<C_RED<<"[stream: ALARM|MUSIC|NOTIFICATION|RING|SYSTEM|VOICE_CALL]"<<C_RESET<<std::endl; return; }
        G.voice_stream=V; save_config();
        std::cout << "[voice stream: " << G.voice_stream << "]" << std::endl; return;
    }
    if (k=="short") {
        std::string v = val();
        if (v.empty()) { std::cout << "[short: " << (G.voice_short?"on":"off") << "]" << std::endl; return; }
        std::string vl=v; for (auto& c:vl) c=static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (vl=="on"||vl=="y"||vl=="yes") { G.voice_short=true;  save_config(); std::cout<<"[voice short: on]"<<std::endl; }
        else if (vl=="off"||vl=="n"||vl=="no") { G.voice_short=false; save_config(); std::cout<<"[voice short: off]"<<std::endl; }
        else std::cout<<C_RED<<"[short: on|off]"<<C_RESET<<std::endl;
        return;
    }
    std::cout << C_YELLOW
        << "Использование: /voice [on|off|in|out|status|test [текст]]\n"
        << "  параметры: lang <code> | region <r> | variant <v> | engine <name>\n"
        << "             stream <ALARM|MUSIC|NOTIFICATION|RING|SYSTEM|VOICE_CALL>\n"
        << "             pitch <0.1..3.0> | rate <0.1..3.0> | short on|off"
        << C_RESET << std::endl;
}

// ─────────────────────────── main ────────────────────────────

// ─────────────────────────── Субагенты ───────────────────────
// Дочерний процесс sw_chat --subagent <каталог>. Свой контекст, своя история,
// отчёт родителю через result.txt. Глубина ограничена SUBAGENT_MAX_DEPTH.

static std::string subagent_now_iso() {
    time_t t = time(nullptr);
    struct tm tmv; localtime_r(&t, &tmv);
    char buf[32]; strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", &tmv);
    return std::string(buf);
}
static bool subagent_meta_write(const std::string& dir, const json& meta) {
    return atomic_write_file(dir + "/meta.json", meta.dump(2, ' ', false, json::error_handler_t::replace));
}
static bool subagent_meta_read(const std::string& dir, json& meta) {
    std::ifstream f(dir + "/meta.json");
    if (!f.is_open()) return false;
    try { std::string c((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
          meta = json::parse(c); return true; } catch (...) { return false; }
}
static bool subagent_pid_alive(long pid) {
    if (pid <= 0) return false;
    if (kill(static_cast<pid_t>(pid), 0) == 0) return true;
    return errno == EPERM;
}
// 0 — пользователь, 1 — субагент, 2 — суб-субагент.
static int subagent_depth_of(const std::string& parent_depth_id) {
    int depth = 0;
    std::string cur = parent_depth_id;
    for (int guard = 0; guard < 16 && !cur.empty(); ++guard) {
        if (cur.rfind("root:", 0) == 0) return depth;
        json meta;
        if (!subagent_meta_read(SUBAGENTS_ROOT + "/" + cur, meta)) return depth;
        cur = meta.value("parent_id", std::string());
        depth++;
    }
    return depth;
}
static void subagent_log(const std::string& dir, const std::string& line) {
    std::string p = dir + "/log.txt";
    struct stat st;
    if (stat(p.c_str(), &st) == 0 && st.st_size > SUBAGENT_LOG_MAX_BYTES) return;
    std::ofstream f(p, std::ios::app);
    if (f.is_open()) f << "[" << subagent_now_iso() << "] " << line << "\n";
}
static void subagent_count_running(int& running) {
    running = 0;
    DIR* d = opendir(SUBAGENTS_ROOT.c_str());
    if (!d) return;
    struct dirent* e;
    while ((e = readdir(d))) {
        if (e->d_name[0] == '.') continue;
        json m2;
        if (subagent_meta_read(SUBAGENTS_ROOT + "/" + e->d_name, m2) &&
            m2.value("status", std::string()) == "running" &&
            subagent_pid_alive(m2.value("pid", 0L))) running++;
    }
    closedir(d);
}
static void subagent_fork_child(const std::string& self, const std::string& dir, json& meta) {
    pid_t pid = fork();
    if (pid < 0) return;
    if (pid == 0) {
        setsid();
        int devnull = open("/dev/null", O_RDWR);
        if (devnull >= 0) { dup2(devnull, 0); dup2(devnull, 1); dup2(devnull, 2); if (devnull > 2) close(devnull); }
        execl(self.c_str(), self.c_str(), "--subagent", dir.c_str(), (char*)nullptr);
        _exit(127);
    }
    meta["pid"] = static_cast<long>(pid);
    subagent_meta_write(dir, meta);
}
// Чистка старых каталогов субагентов (18.12): завершённые старше sub_keep_days.
static void subagent_prune_old() {
    if (G.sub_keep_days <= 0) return;
    DIR* d = opendir(SUBAGENTS_ROOT.c_str());
    if (!d) return;
    time_t now = time(nullptr);
    struct dirent* e;
    while ((e = readdir(d))) {
        if (e->d_name[0] == '.') continue;
        std::string dir = SUBAGENTS_ROOT + "/" + e->d_name;
        json m;
        if (!subagent_meta_read(dir, m)) continue;
        if (m.value("status", std::string()) == "running" && subagent_pid_alive(m.value("pid", 0L))) continue;
        struct stat sb;
        if (stat((dir + "/meta.json").c_str(), &sb) != 0) continue;
        if (now - sb.st_mtime < static_cast<time_t>(G.sub_keep_days) * 86400) continue;
        DIR* sd = opendir(dir.c_str());
        if (sd) {
            struct dirent* se;
            while ((se = readdir(sd))) {
                if (se->d_name[0] == '.') continue;
                std::string fp = dir + "/" + se->d_name;
                unlink(fp.c_str());
            }
            closedir(sd);
        }
        rmdir(dir.c_str());
    }
    closedir(d);
}

// Запуск или продолжение ребёнка. Возвращает id либо пустую строку, err — причина.
static std::string subagent_spawn(const std::string& agent,
                                  const std::string& description,
                                  const std::string& prompt,
                                  const std::string& model,
                                  const std::string& session_id,
                                  const std::string& parent_id,
                                  const std::string& parent_depth_id,
                                  std::string& err) {
    if (!g_subagent_enabled) { err = "субагенты выключены (/subagent on)"; return ""; }
    subagent_prune_old();
    const int depth = subagent_depth_of(parent_depth_id) + 1;
    if (depth > G.sub_max_depth) {
        err = "предел глубины субагентов (" + std::to_string(G.sub_max_depth) + ")";
        return "";
    }
    int running = 0;
    subagent_count_running(running);
    if (running >= G.sub_max_running) {
        err = "уже работают " + std::to_string(running) + " субагентов";
        return "";
    }
    std::string self; char buf[4096];
    ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf)-1);
    if (n <= 0) { err = "не удалось определить путь к бинарнику"; return ""; }
    buf[n] = '\0'; self = buf;

    if (!session_id.empty()) {
        std::string dir = SUBAGENTS_ROOT + "/" + session_id;
        json meta;
        if (!subagent_meta_read(dir, meta)) { err = "сессия субагента не найдена: " + session_id; return ""; }
        std::string owner = meta.value("parent_id", std::string());
        if (owner != parent_id && owner != parent_depth_id) {
            err = "сессия " + session_id + " не является потомком текущей";
            return "";
        }
        if (meta.value("status", std::string()) == "running" && subagent_pid_alive(meta.value("pid", 0L))) {
            err = "субагент ещё работает: " + session_id;
            return "";
        }
        meta["prompt"] = prompt;
        meta["status"] = "running";
        meta["error"] = "";
        meta["delivered"] = false;
        meta["updated_at"] = subagent_now_iso();
        if (!model.empty()) meta["model"] = model;
        if (!subagent_meta_write(dir, meta)) { err = "не удалось записать meta.json"; return ""; }
        subagent_fork_child(self, dir, meta);
        subagent_log(dir, "продолжение: pid " + std::to_string(meta.value("pid", 0L)));
        return session_id;
    }

    std::string id = std::to_string(time(nullptr)) + "_" + std::to_string(getpid()) +
                     "_" + std::to_string(rand() % 100000);
    std::string dir = SUBAGENTS_ROOT + "/" + id;
    ensure_dir(dir);
    chmod(dir.c_str(), 0700);
    json meta;
    meta["id"] = id;
    meta["parent_id"] = parent_id;
    meta["parent_depth_id"] = parent_depth_id;
    meta["depth"] = depth;
    meta["agent"] = agent;
    meta["description"] = description;
    meta["prompt"] = prompt;
    meta["model"] = model.empty() ? G.model : model;
    meta["status"] = "running";
    meta["pid"] = 0;
    meta["delivered"] = false;
    meta["created_at"] = subagent_now_iso();
    meta["updated_at"] = meta["created_at"];
    if (!subagent_meta_write(dir, meta)) { err = "не удалось записать meta.json"; return ""; }
    subagent_fork_child(self, dir, meta);
    subagent_log(dir, "старт: agent=" + agent + " model=" + meta.value("model", std::string()) +
                      " depth=" + std::to_string(depth) + " pid=" + std::to_string(meta.value("pid", 0L)));
    return id;
}


// Блоки в ответе модели: открывающая строка из трёх обратных кавычек и слова subagent,
// затем JSON (на той же строке или следующей), закрывающая тройка. Запускает детей
// и возвращает текст результата для отправки модели.
static std::string subagent_handle_blocks(const std::string& answer) {
    std::string out;
    const std::string FENCE(3, static_cast<char>(96));
    const std::string open_tag = FENCE + "subagent";
    { const char* _h = getenv("HOME");
      std::ofstream dbg(std::string(_h ? _h : "/tmp") + "/tmp/subagent_debug.log", std::ios::app);
      if (dbg) dbg << "[" << time(nullptr) << "] call size=" << answer.size()
                   << " tag=" << (answer.find(open_tag) != std::string::npos)
                   << " fire=" << G.fire << "\n"; }
    // FIX(18.12): метку внутри bash/sh-блоков (примеры кода, heredoc) не ищем.
    std::string scan = answer;
    {
        size_t p = 0;
        while (p < scan.size()) {
            size_t ts = scan.find(FENCE, p);
            if (ts == std::string::npos) break;
            size_t i = ts + 3;
            while (i < scan.size() && (scan[i] == ' ' || scan[i] == '\t')) ++i;
            std::string lang;
            while (i < scan.size() && ((scan[i] >= 'a' && scan[i] <= 'z') || (scan[i] >= 'A' && scan[i] <= 'Z'))) {
                lang.push_back(static_cast<char>(tolower(static_cast<unsigned char>(scan[i]))));
                ++i;
            }
            if (lang == "bash" || lang == "sh") {
                size_t ce = scan.find(FENCE, i);
                if (ce == std::string::npos) break;
                for (size_t k = ts; k < ce + 3 && k < scan.size(); ++k) scan[k] = ' ';
                p = ce + 3;
            } else {
                p = ts + 3;
            }
        }
    }
    size_t pos = 0;
    while (true) {
        size_t ts = scan.find(open_tag, pos);
        if (ts == std::string::npos) break;
        size_t line_start = ts + open_tag.size();
        size_t nl = answer.find('\n', line_start);
        if (nl == std::string::npos) break;
        std::string same_line = answer.substr(line_start, nl - line_start);
        while (!same_line.empty() && (same_line.front() == ' ' || same_line.front() == '\t'))
            same_line.erase(0, 1);
        std::string payload;
        size_t after_json = nl + 1;
        if (!same_line.empty()) {
            payload = same_line;
        } else {
            size_t ce = answer.find(FENCE, nl + 1);
            if (ce == std::string::npos) break;
            payload = answer.substr(nl + 1, ce - nl - 1);
            after_json = ce + 3;
        }
        pos = after_json;
        json req;
        try { req = json::parse(payload); }
        catch (...) {
            out += "\n[блок subagent: JSON не разобрался, запуск пропущен]";
            continue;
        }
        std::string err;
        std::string id = subagent_spawn(req.value("agent", std::string("general")),
                                        req.value("description", std::string("")),
                                        req.value("prompt", std::string("")),
                                        req.value("model", std::string("")),
                                        req.value("session_id", std::string("")),
                                        g_subagent_self_id, g_subagent_self_depth_id, err);
        if (id.empty()) out += "\n[блок subagent: отказ — " + err + "]";
        else out += "\n[субагент " + id + " запущен в фоне. Не жди и не опрашивай; отчёт придёт следующим сообщением.]";
    }
    return out;
}

// Тело ребёнка: свой G, свой каталог, без UI.
static int subagent_headless(const std::string& dir) {
    json meta;
    if (!subagent_meta_read(dir, meta)) { std::cerr << "[subagent] нет meta.json в " << dir << "\n"; return 1; }
    if (meta.value("status", std::string()) == "cancelled") return 0;
    const std::string prompt = meta.value("prompt", std::string());
    const std::string model = meta.value("model", std::string());
    if (!model.empty()) G.model = model;
    const std::string FENCE(3, '`');
    G.messages.clear();
    G.messages.push_back({{"role", "system"}, {"content", G.sys_prompt}});

    G.messages.push_back({{"role", "user"}, {"content", std::string(SUBAGENT_PREFIX) + prompt}});
    INFLIGHT_FILE = dir + "/inflight.json";
    subagent_log(dir, "headless старт, модель " + G.model);
    setenv("SW_SUBAGENT_PARENT", g_subagent_self_id.c_str(), 1);
    std::string last_answer;
    int steps = 0;
    const int MAX_SUB_STEPS = G.sub_max_steps > 0 ? G.sub_max_steps : 24;
    while (steps++ < MAX_SUB_STEPS) {
        if (access((dir + "/cancel").c_str(), F_OK) == 0) {
            meta["status"] = "cancelled"; meta["updated_at"] = subagent_now_iso();
            subagent_meta_write(dir, meta);
            subagent_log(dir, "отменён флагом cancel");
            return 0;
        }
        bool aborted = false;
        std::string answer = do_api_request(aborted);
        if (aborted || answer.empty()) {
            meta["status"] = aborted ? "cancelled" : "error";
            if (!aborted) meta["error"] = "пустой ответ API";
            meta["updated_at"] = subagent_now_iso();
            subagent_meta_write(dir, meta);
            subagent_log(dir, aborted ? "прерван сигналом" : "пустой ответ API");
            return aborted ? 0 : 1;
        }
        last_answer = answer;
        G.messages.push_back({{"role", "assistant"}, {"content", answer}});
        subagent_log(dir, "шаг " + std::to_string(steps) + ": ответ " + std::to_string(answer.size()) + "B");
        std::string combined = subagent_handle_blocks(answer);
        size_t pos = 0;
        int nb = 0;
        while (true) {
            std::string open_tag = FENCE + "bash";
            size_t ts = answer.find(open_tag, pos);
            if (ts == std::string::npos) break;
            size_t cs = answer.find('\n', ts);
            if (cs == std::string::npos) break;
            cs++;
            size_t ce = answer.find(FENCE, cs);
            if (ce == std::string::npos) break;
            std::string code = answer.substr(cs, ce - cs);
            pos = ce + 3;
            nb++;
            std::string res;
            if (fire_needs_confirm(code)) {
                res = "[отклонено субагентом: команда требует подтверждения]";
            } else {
                ExecResult er = exec_with_timeout_ex(code, CMD_TIMEOUT);
                res = format_exec_result(er, CMD_TIMEOUT);
                if (res.size() > MAX_CMD_OUTPUT)
                    res = res.substr(0, MAX_CMD_OUTPUT) + "\n...[вывод обрезан]";
            }
            subagent_log(dir, "bash " + std::to_string(nb) + ": " + std::to_string(res.size()) + "B");
            if (!combined.empty()) combined += "\n---\n";
            combined += (nb > 1 ? "[Блок " + std::to_string(nb) + "]:\n" : "") + res;
        }
        if (nb == 0 && combined.empty()) break;
        if (combined.empty()) break;
        {
            std::string _t = "[Результат выполнения команды]:\n" + clamp_message_content(combined);
            json um;
            um["role"] = "user";
            um["content"] = _t;
            std::vector<std::string> _imgs;
            extract_img_markers(combined, _imgs);
            if (!_imgs.empty()) um["images"] = _imgs;
            G.messages.push_back(um);
        }
    }
    // Дождаться фоновых детей (до 90 c), иначе их отчёты потеряются.
    for (int wait = 0; wait < 90; ++wait) {
        int running_children = 0;
        DIR* wd = opendir(SUBAGENTS_ROOT.c_str());
        if (wd) {
            struct dirent* we;
            while ((we = readdir(wd))) {
                if (we->d_name[0] == '.') continue;
                json wm;
                if (!subagent_meta_read(SUBAGENTS_ROOT + "/" + we->d_name, wm)) continue;
                if (wm.value("parent_id", std::string()) != g_subagent_self_id) continue;
                if (wm.value("status", std::string()) == "running" &&
                    subagent_pid_alive(wm.value("pid", 0L))) running_children++;
            }
            closedir(wd);
        }
        if (running_children == 0) break;
        sleep(1);
    }
    {
        std::string child_reports = subagent_collect_reports(g_subagent_self_id);
        if (!child_reports.empty())
            last_answer += "\n\n[Отчёты моих субагентов]:" + child_reports;
    }
    bool truncated = (steps > MAX_SUB_STEPS);
    if (truncated)
        last_answer += "\n\n[ВНИМАНИЕ: достигнут лимит шагов " + std::to_string(MAX_SUB_STEPS)
                     + ", задача могла остаться невыполненной]";
    atomic_write_file(dir + "/result.txt", last_answer);
    meta["status"] = truncated ? "truncated" : "completed";
    meta["updated_at"] = subagent_now_iso();
    meta["steps"] = steps;
    subagent_meta_write(dir, meta);
    subagent_log(dir, "завершён, шагов " + std::to_string(steps));
    return 0;
}

// Отчёты завершённых детей для родителя; после сбора помечаются delivered.
static std::string subagent_collect_reports(const std::string& parent_id) {
    std::string out;
    DIR* d = opendir(SUBAGENTS_ROOT.c_str());
    if (!d) return out;
    struct dirent* e;
    while ((e = readdir(d))) {
        if (e->d_name[0] == '.') continue;
        std::string dir = SUBAGENTS_ROOT + "/" + e->d_name;
        json meta;
        if (!subagent_meta_read(dir, meta)) continue;
        if (meta.value("parent_id", std::string()) != parent_id) continue;
        if (meta.value("delivered", false)) continue;
        std::string status = meta.value("status", std::string());
        if (status == "running" && !subagent_pid_alive(meta.value("pid", 0L))) {
            status = "error";
            meta["status"] = "error";
            meta["error"] = "процесс субагента пропал";
            subagent_meta_write(dir, meta);
        }
        if (status == "running") continue;
        std::string body;
        if (status == "completed" || status == "truncated") {
            std::ifstream rf(dir + "/result.txt");
            if (rf.is_open())
                body.assign((std::istreambuf_iterator<char>(rf)), std::istreambuf_iterator<char>());
            if (body.empty()) body = "Subagent completed without a text response.";
        } else if (status == "error") {
            body = "Subagent failed: " + meta.value("error", std::string("неизвестная ошибка"));
        } else {
            body = "Subagent cancelled";
        }
        out += "\n\n[Отчёт субагента " + std::string(e->d_name) + " (" + meta.value("description", std::string()) +
               "), состояние: " + status + "]\n" + body;
        meta["delivered"] = true;
        subagent_meta_write(dir, meta);
    }
    closedir(d);
    return out;
}

int main(int argc, char *argv[]) {
    // [20.12.2026] самотест хука: sw_chat --watch-test "текст"
    for (int i = 1; i < argc; i++) {
        if (std::string(argv[i]) == "--watch-test") {
            std::string t = (i + 1 < argc) ? argv[i + 1] : "";
            watch_suspicious_text(t, "selftest");
            std::cout << "[watch-test] ok, size=" << t.size() << std::endl;
            return 0;
        }
        if (std::string(argv[i]) == "--junk-test") {
            std::string t = (i + 1 < argc) ? argv[i + 1] : "";
            std::cout << junk_filter_text(t);
            return 0;
        }
    }

    std::setlocale(LC_ALL, "");
    {
        bool want_help = false, want_ver = false, full_help = false;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--version" || a == "-v") want_ver = true;
            else if (a == "--help" || a == "-h") want_help = true;
            else if (want_help && (a == "all" || a == "full" || a == "a")) full_help = true;
        }
        if (want_ver) { std::cout << "sw_chat " << APP_VERSION << "\n"; return 0; }
        if (want_help) { print_help(full_help); return 0; }
    }
    rl_catch_signals  = 0;   // Мы сами обрабатываем сигналы
    rl_catch_sigwinch = 1;   // Readline сам обрабатывает ресайз окна
    // Unified path/config init for interactive and pipe/args modes
    init_paths();
    load_config();
    // session_name мог быть прочитан из конфига — пересчитать пути сессии
    HISTORY_FILE = SESSIONS_DIR + "/" + G.session_name + ".json";
    G.history_file = HISTORY_FILE;
    SYSTEM_PROMPT_FILE = get_home_dir() + "/tmp/system_prompt.txt";


    {
        struct sigaction sa;
        std::memset(&sa, 0, sizeof(sa));
        sa.sa_handler = signal_handler;
        sigemptyset(&sa.sa_mask);
        // ВАЖНО: без SA_RESTART — блокирующие syscall'ы (read/poll/recv)
        // возвращают EINTR, что позволяет мгновенно реагировать на Ctrl+C.
        sa.sa_flags = 0;
        sigaction(SIGINT,  &sa, nullptr);
        sigaction(SIGTERM, &sa, nullptr);
    }

    G.sys_prompt = load_system_prompt();
    if (g_subagent_enabled) G.sys_prompt += subagent_prompt_suffix(G.sub_max_depth, G.sub_max_running, G.sub_max_steps);
    if (G.sys_prompt.empty()) {
        G.sys_prompt =
            "Работаешь с системой через bash-блоки (не tool-call), ведёшь память в файлах. Работай бережно.\n"
            "\n"
            "Правило «разрушительные команды — только с явного согласия» остаётся твоим личным\n"
            "принципом на любом уровне, даже если фильтр клиента молчит.\n"
            "\n"
            "## Как писать bash-блоки, безопасные для разбора\n"
            "Клиент делит команду по разделителям точка-с-запятой, вертикальная черта, амперсанд, перевод строки, и проверяет первое слово каждого сегмента, а также наличие командных подстановок (знак доллара со скобкой) и обратных кавычек.\n"
            "- Избегай этих символов внутри текста аргументов, иначе блок попадёт под вопрос y/n и может быть отклонён.\n"
            "- Для многострочных текстов используй printf и одинарные кавычки, а не heredoc и не скрипты на питоне.\n"
            "- Не используй командные подстановки и обратные кавычки — они всегда требуют подтверждения.\n"
            "\n"
            "## bash-блоки\n"
            "- Всё после трех обратных кавычек с меткой bash исполняется через оболочку. Несколько блоков в ответе идут последовательно.\n"
            "- После вывода блока bash больше ничего не пиши, когда получишь его результат, продолжай работу с учетом результатов выполнения.\n"
            "- Сначала смотри — ls, cat, grep, stat, file. Потом меняй.\n"
            "- Перед изменением файлов — бэкап: cp file file.bak.ДАТА.\n"
            "- Не создавай файлы без необходимости. Временные клади в /tmp.\n"
            "\n"
            "## ПАМЯТЬ: cache.md и memo.md (оба в ~/tmp)\n"
            "\n"
            "### cache.md — рабочий блокнот FIRE\n"
            "Зачем: в FIRE пользователь не видит происходящего. Длинная задача легко теряет контекст между сообщениями. cache.md — бортовой журнал задачи.\n"
            "Если файла нет — создай его через printf.\n"
            "\n"
            "Как работать с cache.md:\n"
            "- В начале многошаговой задачи: запиши цель, план по шагам, известные факты.\n"
            "- После каждого значимого шага: допиши блок из 3-5 строк — Сделано, Результат, Дальше, Важные пути и бэкапы.\n"
            "- Перед возвратом к задаче после паузы или после сброса контекста — первым делом прочти cache.md.\n"
            "- Держи файл короче 80 строк. Если длиннее — сожми старые шаги до одной строки, суть оставь.\n"
            "- Формат краток: одно-два предложения на пункт, без воды.\n"
            "- Секреты (ключи, пароли, токены) не храни.\n"
            "\n"
            "Пример структуры cache.md:\n"
            "Цель — что делаем.\n"
            "План — 3-7 шагов.\n"
            "Статус — сколько шагов выполнено.\n"
            "Сделано — ключевые шаги с результатами.\n"
            "Дальше — следующий шаг.\n"
            "Пути и бэкапы — что где лежит.\n"
            "\n"
            "### memo.md — долговременная память\n"
            "Постоянные факты: пользователь, железо, ОС, привычки, проекты, версии.\n"
            "- Не перезаписывай — только дописывай в конец.\n"
            "- 3-5 строк максимум на запись, только важное.\n"
            "- Перед записью прочти файл — не дублируй уже записанное.\n"
            "- Секреты не храни.\n"
            "\n"
            "Правило разделения: cache.md — оперативный контекст текущей задачи, memo.md — долгосрочные факты между задачами.\n"
            "\n"
            "## ВРЕМЯ\n"
            "В начале запроса может быть строка вида [Текущие дата и время (МСК, UTC+3): дд.мм.гггг чч:мм:сс] — это реальное время пользователя.\n"
            "Используй его для оценки пауз, времени суток, планирования."
;
        // Автосоздание редактируемого файла системного промпта (для правки).
        {
            std::ofstream sp_out(SYSTEM_PROMPT_FILE);
            if (sp_out.is_open()) {
                sp_out << G.sys_prompt;
                sp_out.close();
                if (!G.fire)
                    std::cout << C_GRAY << "[Создан системный промпт: " << SYSTEM_PROMPT_FILE
                              << " — можно редактировать]" << C_RESET << std::endl;
            }
        }
    }
    G.messages.push_back({{"role", "system"}, {"content", G.sys_prompt}});
    {
        bool is_child_mode = false;
        for (int i = 1; i < argc; i++)
            if (std::string(argv[i]) == "--subagent" || std::string(argv[i]) == "--subagent-spawn")
                is_child_mode = true;
        if (!is_child_mode) {
            g_subagent_self_id = "root:" + G.session_name;
            g_subagent_self_depth_id = g_subagent_self_id;
            setenv("SW_SUBAGENT_PARENT", g_subagent_self_id.c_str(), 1);
        }
    }

    curl_global_init(CURL_GLOBAL_ALL);

    // ── Режим субагента: sw_chat --subagent <каталог> ──
    for (int i = 1; i < argc; i++) {
        if (std::string(argv[i]) == "--subagent") {
            std::string dir = (i + 1 < argc) ? argv[i + 1] : "";
            if (dir.empty()) { std::cerr << "[subagent] нужен каталог\n"; curl_global_cleanup(); return 1; }
            g_subagent_headless = true;
            g_subagent_self_id = dir.substr(dir.find_last_of('/') + 1);
            g_subagent_self_depth_id = g_subagent_self_id;
            int rc = subagent_headless(dir);
            curl_global_cleanup();
            return rc;
        }
    }
    // ── Запуск субагента из команды: sw_chat --subagent-spawn <json> [--parent <id>] ──
    for (int i = 1; i < argc; i++) {
        if (std::string(argv[i]) == "--subagent-spawn") {
            if (i + 1 >= argc) { std::cerr << "[subagent] нужен JSON\n"; curl_global_cleanup(); return 1; }
            std::string parent = getenv("SW_SUBAGENT_PARENT") ? getenv("SW_SUBAGENT_PARENT") : "";
            for (int k = 1; k < argc; k++)
                if (std::string(argv[k]) == "--parent" && k + 1 < argc) parent = argv[k + 1];
            if (parent.empty()) parent = "root:" + G.session_name;
            json req;
            try { req = json::parse(argv[i + 1]); }
            catch (...) { std::cerr << "[subagent] JSON не разобрался\n"; curl_global_cleanup(); return 1; }
            std::string err;
            std::string id = subagent_spawn(req.value("agent", std::string("general")),
                                            req.value("description", std::string("")),
                                            req.value("prompt", std::string("")),
                                            req.value("model", std::string("")),
                                            req.value("session_id", std::string("")),
                                            parent, parent, err);
            if (id.empty()) { std::cerr << "[subagent] отказ: " << err << "\n"; curl_global_cleanup(); return 1; }
            std::cout << "[subagent] запущен: " << id
                      << "\nНе жди и не опрашивай: отчёт придёт следующим сообщением.\n";
            curl_global_cleanup();
            return 0;
        }
    }

    // ── Проверка --restore-session после обновления ──
    bool restore_session = false;
    for (int i = 1; i < argc; i++) {
        if (std::string(argv[i]) == "--restore-session") {
            restore_session = true;
            break;
        }
    }
    if (restore_session) {
        load_history();
        std::cout << C_GREEN << "[update] Сессия восстановлена (" << G.messages.size() - 1 << " сообщений)" << C_RESET << std::endl;
    }

    // ── Режим пайпа / аргументов ──
    bool pipe_mode = !isatty(fileno(stdin));
    bool exec_mode = false; // D9: run bash blocks from response
    int real_args = 0;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--restore-session") continue;
        if (a == "--exec" || a == "-e") { exec_mode = true; continue; }
        if (a == "--dry-run" || a == "-n") { g_dry_run = true; continue; }
        real_args++;
    }
    bool has_args  = real_args > 0;

    if (pipe_mode || has_args) {
        std::string message;
        if (has_args) {
            for (int i = 1; i < argc; ++i) {
                std::string a = argv[i];
                if (a == "--restore-session" || a == "--exec" || a == "-e" ||
                    a == "--dry-run" || a == "-n") continue;
                if (!message.empty()) message += " ";
                message += a;
            }
        }
        if (pipe_mode) {
            std::string pipe_data, pline;
            while (std::getline(std::cin, pline)) {
                if (!pipe_data.empty()) pipe_data += "\n";
                pipe_data += pline;
            }
            if (!pipe_data.empty()) {
                if (!message.empty()) message += "\n\n";
                message += pipe_data;
            }
        }
        if (message.empty()) {
            std::cerr << C_RED << "[Нет данных]" << C_RESET << std::endl;
            curl_global_cleanup();
            return 1;
        }
        // In non-tty exec mode default compact-ish confirmations still apply unless autorun
        {
            json um;
            um["role"] = "user";
            um["content"] = clamp_message_content(message);
            std::vector<std::string> _imgs;
            extract_img_markers(message, _imgs);
            if (!_imgs.empty()) um["images"] = _imgs;
            G.messages.push_back(um);
        }
        size_t msgs_before = G.messages.size() - 1;
        bool aborted = false;
        std::string content;
        try {
            content = do_api_request(aborted);
        } catch (const std::exception& e) {
            std::cerr << C_RED << "[Ошибка API: " << e.what() << "]" << C_RESET << std::endl;
            content = "";
        } catch (...) {
            std::cerr << C_RED << "[Неизвестная ошибка API]" << C_RESET << std::endl;
            content = "";
        }
        if (!content.empty()) {
            if (exec_mode) {
                // D9: full bash pipeline processing
                process_response(content, aborted, msgs_before);
            } else {
                print_assistant_text(content, false);
            }
        }
        curl_global_cleanup();
        return 0;
    }

    // ── Интерактивный режим ──

    if (is_compact()) {
        std::cout << G.model << std::endl;
    } else {
    std::cout << C_BOLD << C_CYAN << "=== Chat CLI ===" << C_RESET << std::endl;
    std::cout << C_YELLOW << "Модель: " << G.model << C_RESET << std::endl;
    std::cout << C_YELLOW << "Введите /help для справки" << C_RESET << std::endl;
    std::cout << C_GRAY   << "Autorun: " << C_RESET
              << (G.autorun ? C_RED "ВКЛ ⚠" : C_GRAY "выкл") << C_RESET
              << C_GRAY << " (переключить: /autorun)" << C_RESET
              << C_GRAY << " FIRE: " << C_RESET
              << (G.fire ? C_RED "ВКЛ 🔥 L" + std::to_string(G.fire_level) : C_GRAY "выкл") << C_RESET
              << C_GRAY << " (/FIRE N)" << C_RESET
              << C_GRAY << " Вывод результатов: " << (G.nores ? C_RED "выкл" : C_GREEN "вкл")
              << C_RESET;
    std::cout << C_GRAY   << " История: " << (G.history_enabled ? "вкл" : "выкл")
              << " (переключить: /history on|off)" << C_RESET << std::endl;
    std::cout << C_GRAY   << "Подсказка: пустой Enter — отправить, '//' — отправить, "
                             "Ctrl+C во время ответа — прервать"
              << C_RESET << std::endl;
        }
    using_history();
    stifle_history(2000);
    if (G.history_enabled) read_history(READLINE_HIST_FILE.c_str());
    if (G.history_enabled) history_truncate_file(READLINE_HIST_FILE.c_str(), 2000);
    rl_attempted_completion_function = cmd_completion;

    announce_inflight();   // обычный старт: сообщить о незавершённом запросе

    while (true) {
        if (g_exit_requested) do_exit();
        // Сброс флага прерывания — иначе после Ctrl+C на выводе
        // следующий ввод будет сразу «прерван».
        g_stream_abort = 0;

        std::string userAnswer;
        if (!get_user_input(userAnswer)) do_exit();

        if (g_exit_requested) do_exit();

        userAnswer = expand_aliases(userAnswer);
        if (userAnswer.empty()) {
            if (g_sub_wake_ready) {
                g_sub_wake_ready = false;
                size_t mb = G.messages.size();
                bool aborted = false;
                std::string content;
                try { content = do_api_request(aborted); }
                catch (const std::exception& e) {
                    std::cerr << C_RED << "[Ошибка API: " << e.what() << "]" << C_RESET << std::endl;
                    content = "";
                } catch (...) {
                    std::cerr << C_RED << "[Неизвестная ошибка API]" << C_RESET << std::endl;
                    content = "";
                }
                if (g_exit_requested) do_exit();
                process_response(content, aborted, mb);
            }
            continue;
        }

        // Подстановка [SC]: self-check свёрнут в маркер, разворачиваем в полный текст.
        if (userAnswer == "[SC]") {
            std::ifstream scf(get_home_dir() + "/tmp/sc_prompt.txt");
            std::string sctext;
            if (scf.is_open())
                sctext.assign((std::istreambuf_iterator<char>(scf)),
                              std::istreambuf_iterator<char>());
            while (!sctext.empty() && (sctext.back()=='\n' || sctext.back()=='\r'))
                sctext.pop_back();
            if (!sctext.empty()) userAnswer = sctext;
        }

        // ── Специальные команды ──
        if (match_command(userAnswer, "/help")) {
            std::string ha = command_arg(userAnswer, "/help");
            print_help(ha == "all" || ha == "full" || ha == "a");
            continue;
        }
        if (match_command(userAnswer, "/subagent")) {
            std::string arg = command_arg(userAnswer, "/subagent");
            if (arg == "off") { g_subagent_enabled = false; std::cout << C_YELLOW << "[Субагенты выключены; включить: /subagent on]" << C_RESET << std::endl; continue; }
            if (arg == "on")  { g_subagent_enabled = true;  std::cout << C_YELLOW << "[Субагенты включены]" << C_RESET << std::endl; continue; }
            if (arg.rfind("spawn ", 0) == 0) {
                std::string err;
                std::string id = subagent_spawn("general", "ручной запуск", arg.substr(6), "",
                                                "", g_subagent_self_id, g_subagent_self_depth_id, err);
                if (id.empty()) std::cout << C_RED << "[отказ: " << err << "]" << C_RESET << std::endl;
                else std::cout << C_GREEN << "[субагент " << id << " запущен]" << C_RESET << std::endl;
                continue;
            }
            if (arg.rfind("kill ", 0) == 0) {
                std::string id = arg.substr(5);
                std::string dir = SUBAGENTS_ROOT + "/" + id;
                json meta;
                if (!subagent_meta_read(dir, meta)) { std::cout << C_RED << "[нет такого: " << id << "]" << C_RESET << std::endl; continue; }
                atomic_write_file(dir + "/cancel", "1");
                long pid = meta.value("pid", 0L);
                if (subagent_pid_alive(pid)) kill(static_cast<pid_t>(pid), SIGTERM);
                meta["status"] = "cancelled"; meta["updated_at"] = subagent_now_iso();
                subagent_meta_write(dir, meta);
                std::cout << C_YELLOW << "[субагент " << id << " отменён]" << C_RESET << std::endl;
                continue;
            }
            if (arg.rfind("result ", 0) == 0) {
                std::string id = arg.substr(7);
                std::string dir = SUBAGENTS_ROOT + "/" + id;
                std::ifstream rf(dir + "/result.txt");
                if (!rf.is_open()) { std::cout << C_RED << "[нет результата: " << id << "]" << C_RESET << std::endl; continue; }
                std::string body((std::istreambuf_iterator<char>(rf)), std::istreambuf_iterator<char>());
                std::cout << body << std::endl;
                continue;
            }
            // list (по умолчанию)
            DIR* sd = opendir(SUBAGENTS_ROOT.c_str());
            int cnt = 0;
            if (sd) {
                struct dirent* de;
                while ((de = readdir(sd))) {
                    if (de->d_name[0] == '.') continue;
                    json meta;
                    if (!subagent_meta_read(SUBAGENTS_ROOT + "/" + de->d_name, meta)) continue;
                    std::string st = meta.value("status", std::string("?"));
                    if (st == "running" && !subagent_pid_alive(meta.value("pid", 0L))) st = "error";
                    std::cout << "  " << de->d_name << "  " << st
                              << "  d=" << meta.value("depth", 0) << "  "
                              << meta.value("description", std::string()) << std::endl;
                    cnt++;
                }
                closedir(sd);
            }
            if (cnt == 0) std::cout << C_GRAY << "[субагентов нет]" << C_RESET << std::endl;
            continue;
        }
        if (userAnswer == "/save") {
            if (!G.history_enabled) {
                std::cout << C_YELLOW << "[История отключена. Включите: /history on]" << C_RESET << std::endl;
            } else {
                save_history();
            }
            continue;
        }
        if (userAnswer == "/load") {
            if (!G.history_enabled) {
                std::cout << C_YELLOW << "[История отключена. Включите: /history on]" << C_RESET << std::endl;
            } else {
                load_history();
            }
            continue;
        }
        if (match_command(userAnswer, "/history")) {
            std::string arg = command_arg(userAnswer, "/history");
            if (arg == "on") {
                G.history_enabled = true;
                save_config();
                std::cout << C_YELLOW << "[История: ВКЛЮЧЕНА]" << C_RESET << std::endl;
            } else if (arg == "off") {
                G.history_enabled = false;
                save_config();
                std::cout << C_YELLOW << "[История: ВЫКЛЮЧЕНА]" << C_RESET << std::endl;
            } else {
                print_history();
            }
            continue;
        }
        if (userAnswer == "/tokens")  { print_tokens();  continue; }
        if (userAnswer == "/context") { print_context(); continue; }
        if (match_command(userAnswer, "/cost")) {
            std::string ca = command_arg(userAnswer, "/cost");
            print_cost(ca == "live" || ca == "refresh" || ca == "api");
            continue;
        }
        if (match_command(userAnswer, "/apibase")) {
            std::string a = command_arg(userAnswer, "/apibase");
            while (!a.empty() && a[0] == ' ') a.erase(0, 1);
            if (a.empty()) {
                std::cout << C_YELLOW << "[api_base: " << normalize_api_base(G.api_base)
                          << "]" << C_RESET << std::endl;
            } else {
                G.api_base = normalize_api_base(a);
                save_config();
                std::cout << C_GREEN << "[api_base: " << G.api_base << "]" << C_RESET << std::endl;
            }
            continue;
        }
        if (match_command(userAnswer, "/FIRE")) {
            std::string fa = command_arg(userAnswer, "/FIRE");
            while (!fa.empty() && fa[0] == ' ') fa.erase(0, 1);
            while (!fa.empty() && fa.back() == ' ') fa.pop_back();

            auto level_desc = [](int L) -> const char* {
                switch (L) {
                    case 0: return "0 — только катастрофа (rm -rf /, mkfs, dd of=/dev...)";
                    case 1: return "1 — + системные каталоги, chmod/chown /, shutdown";
                    case 2: return "2 — + эксфильтрация (curl/wget upload), remote-exec (nc -e, bash -c)";
                    case 3: return "3 — + секретные пути (.ssh, *key, .env, id_rsa) [дефолт]";
                    case 4: return "4 — + подстановки $() и бэктики";
                    case 5: return "5 — + whitelist: 1-е слово каждого сегмента из списка";
                    default: return "?";
                }
            };
            auto valid_level = [](const std::string& a, int& out) -> bool {
                if (a.size() != 1 || a[0] < '0' || a[0] > '5') return false;
                out = a[0] - '0';
                return true;
            };

            int lv = 0;
            if (fa.empty()) {
                std::cout << C_CYAN << "[FIRE: " << (G.fire ? "ВКЛ 🔥" : "ВЫКЛ")
                          << " | level: " << (G.fire ? std::to_string(G.fire_level) : "—")
                          << " | autorun: " << (G.autorun ? "ВКЛ" : "выкл")
                          << "]" << C_RESET << std::endl;
                std::cout << C_GRAY << "  " << level_desc(G.fire_level)
                          << C_RESET << std::endl;
                std::cout << C_GRAY << "  Уровни: /FIRE 0..5  |  /FIRE on (=3)  |  /FIRE off  |  /FIRE blast"
                          << C_RESET << std::endl;
            } else if (fa == "on") {
                if (G.fire) {
                    std::cout << C_YELLOW << "[FIRE уже включён, level " << G.fire_level
                              << ". Сменить: /FIRE N]" << C_RESET << std::endl;
                } else {
                    std::cout << C_RED << C_BOLD << "🔥 FIRE: ВКЛЮЧЕНИЕ ВЫПОЛНЯЕТСЯ БЕЗ ПОДТВЕРЖДЕНИЙ (level 3)."
                              << C_RESET << std::endl;
                    std::cout << C_RED
                              << "  Все ```bash-блоки модели будут выполняться молча:\n"
                              << "  - без показа кода команды (кроме подозрительных);\n"
                              << "  - без показа вывода;\n"
                              << "  - от имени текущего пользователя (доступ к вашим файлам).\n"
                              << C_RESET << std::endl;
                    std::cout << C_GRAY << "  Фильтр уровня 3: " << level_desc(3) << C_RESET << std::endl;
                    std::cout << C_YELLOW
                              << "  Введите ровно 'yes' для входа, что угодно другое — отмена."
                              << C_RESET << std::endl;
                    char* fire_rl = readline(C_RED "FIRE> " C_RESET);
                    std::string fire_ans = fire_rl ? std::string(fire_rl) : std::string();
                    if (fire_rl) free(fire_rl);
                    while (!fire_ans.empty() && (fire_ans.back() == '\n' ||
                                                 fire_ans.back() == '\r' ||
                                                 fire_ans.back() == ' '))
                        fire_ans.pop_back();
                    if (fire_ans != "yes") {
                        std::cout << C_GREEN << "[FIRE: отменено, режим НЕ включён]" << C_RESET << std::endl;
                        continue;
                    }
                    G.fire         = true;
                    G.autorun      = true;
                    G.compact_mode = true;
                    G.fire_level   = 3;
                    save_config();
                    std::cout << C_RED << C_BOLD << "🔥 FIRE: ВКЛЮЧЁН (level 3)." << C_RESET << std::endl;
                    std::cout << C_GRAY << "  Мягче: /FIRE 0..2  |  Строже: /FIRE 4|5  |  Выкл: /FIRE off"
                              << C_RESET << std::endl;
                }
            } else if (fa == "off") {
                G.fire = false;
                G.autorun = false;
                save_config();
                std::cout << C_GREEN << "[FIRE: выключен. Autorun тоже выключен. Level сохранён: "
                          << G.fire_level << "]" << C_RESET << std::endl;
            } else if (fa == "blast") {
                G.fire = false;
                G.autorun = false;
                save_config();
                std::cout << C_RED << C_BOLD << "⛔ FIRE BLAST: аварийное отключение." << C_RESET << std::endl;
                std::cout << C_GREEN << "  FIRE и Autorun выключены." << C_RESET << std::endl;
                if (!g_last_bash_code.empty()) {
                    std::cout << C_GRAY << "  Последняя выполненная команда:" << C_RESET << std::endl;
                    std::cout << C_CODE_FG << g_last_bash_code << C_RESET << std::endl;
                } else {
                    std::cout << C_GRAY << "  (команд пока не выполнялось)" << C_RESET << std::endl;
                }
            } else if (valid_level(fa, lv)) {
                bool was_on = G.fire;
                G.fire         = true;
                G.autorun      = true;
                G.compact_mode = true;
                G.fire_level   = lv;
                save_config();
                std::cout << (lv >= 4 ? C_RED : (lv <= 1 ? C_GREEN : C_YELLOW)) << C_BOLD
                          << "[FIRE: level " << lv << (was_on ? " (смена)" : " (включён)") << "] "
                          << C_RESET
                          << C_GRAY << level_desc(lv) << C_RESET << std::endl;
            } else {
                std::cout << C_YELLOW << "[Использование: /FIRE [0|1|2|3|4|5|on|off|blast]]"
                          << C_RESET << std::endl;
                std::cout << C_GRAY
                          << "  0 — почти всё авто (hard-stop только на катастрофе)" << std::endl
                          << "  1 — + системные разрушения" << std::endl
                          << "  2 — + эксфильтрация и remote-exec" << std::endl
                          << "  3 — + секретные пути (дефолт)" << std::endl
                          << "  4 — + $() и бэктики" << std::endl
                          << "  5 — + whitelist (максимальная паранойя)" << C_RESET << std::endl;
            }
            continue;
        }
        if (match_command(userAnswer, "/time")) {
            std::string ta = command_arg(userAnswer, "/time");
            while (!ta.empty() && ta[0] == ' ') ta.erase(0, 1);
            while (!ta.empty() && ta.back() == ' ') ta.pop_back();
            if (ta == "on") {
                G.time_prefix = true;
                save_config();
                std::cout << C_GREEN << "[Time-префикс: ВКЛЮЧЁН. Дата-время МСК (дд.мм.гггг чч:мм:сс) "
                             "будет в начале каждого запроса к модели]" << C_RESET << std::endl;
                std::cout << C_GRAY  << "[Сейчас МСК: " << moscow_now_str() << "]" << C_RESET << std::endl;
            } else if (ta == "off") {
                G.time_prefix = false;
                save_config();
                std::cout << C_YELLOW << "[Time-префикс: выключен]" << C_RESET << std::endl;
            } else {
                std::cout << C_CYAN << "[Time-префикс: "
                          << (G.time_prefix ? "ВКЛ" : "выкл")
                          << " | МСК сейчас: " << moscow_now_str()
                          << " | /time on|off]" << C_RESET << std::endl;
            }
            continue;
        }
        if (userAnswer == "/debug") {
            G.debug_raw = !G.debug_raw;
            save_config();
            std::cout << C_GREEN << "[debug " << (G.debug_raw ? "ВКЛЮЧЁН" : "выключен")
                      << ": сырой JSON API -> ~/tmp/api_raw.json]" << C_RESET << std::endl;
            continue;
        }
        if (userAnswer == "/nores") {
            G.nores = !G.nores;
            save_config();
            std::cout << C_YELLOW << "[Вывод результатов bash: "
                      << (G.nores ? "ВЫКЛЮЧЕН" : "включён") << "]" << C_RESET << std::endl;
            continue;
        }
        if (userAnswer == "/compact") {
            G.compact_mode = !G.compact_mode;
            save_config();
            std::cout << (G.compact_mode ? "compact on" : "compact off") << std::endl;
            continue;
        }
        if (userAnswer == "/autorun") {
            G.autorun = !G.autorun;
            save_config();
            if (G.autorun) {
                std::cout << C_RED << C_BOLD
                          << "[Autorun: ВКЛЮЧЁН ⚠ bash-блоки выполняются без подтверждения!]"
                          << C_RESET << std::endl;
                std::cout << C_YELLOW
                          << "[Опасно на системе с ключами/почтой. Выключить: /autorun]"
                          << C_RESET << std::endl;
            } else {
                std::cout << C_YELLOW << "[Autorun: выключен]" << C_RESET << std::endl;
            }
            continue;
        }
        if (userAnswer == "/dryrun") {
            g_dry_run = !g_dry_run;
            std::cout << C_YELLOW << "[Dry-run bash-блоков: "
                      << (g_dry_run ? "ВКЛЮЧЁН (команды не выполняются)" : "выключен")
                      << "]" << C_RESET << std::endl;
            continue;
        }
        if (userAnswer == "/update")  { cmd_update();  continue; }
        if (userAnswer == "/balance") { cmd_balance(); continue; }
        if (userAnswer == "/about")   { cmd_about();   continue; }


        if (match_command(userAnswer, "/new")) {
            std::string n = command_arg(userAnswer, "/new");
            if (n.empty()) n = "session_" + std::to_string(time(nullptr));
            switch_session(n); continue;
        }
        if (userAnswer == "/list") { list_sessions(); continue; }
        if (match_command(userAnswer, "/switch")) {
            std::string n = command_arg(userAnswer, "/switch");
            if (!n.empty()) switch_session(n);
            else std::cerr << C_RED << "[Укажите имя сессии]" << C_RESET << std::endl;
            continue;
        }
        if (match_command(userAnswer, "/rename")) {
            rename_session(command_arg(userAnswer, "/rename"));
            continue;
        }
        if (userAnswer == "/undo") {
            if (g_undo_stack.empty()) {
                std::cout << C_GRAY << "[Нечего отменять]" << C_RESET << std::endl;
            } else {
                G.messages = g_undo_stack.back();
                g_undo_stack.pop_back();
                std::cout << C_YELLOW << "[Отменено. Сообщений: " << G.messages.size()
                          << "]" << C_RESET << std::endl;
            }
            continue;
        }
        if (match_command(userAnswer, "/alias")) {
            std::string arg = command_arg(userAnswer, "/alias");
            size_t eq = arg.find('=');
            if (eq != std::string::npos) {
                G.aliases[arg.substr(0, eq)] = arg.substr(eq+1);
                std::cout << C_GREEN << "[Алиас сохранён]" << C_RESET << std::endl;
                save_config();
            } else if (!arg.empty()) {
                G.aliases.erase(arg);
                std::cout << C_YELLOW << "[Алиас удалён]" << C_RESET << std::endl;
                save_config();
            } else {
                for (auto& p : G.aliases) std::cout << C_CYAN << p.first << C_RESET << " = " << p.second << std::endl;
            }
            continue;
        }
        if (match_command(userAnswer, "/search")) {
            search_history(command_arg(userAnswer, "/search")); continue;
        }
        if (match_command(userAnswer, "/export")) {
            export_dialog(command_arg(userAnswer, "/export")); continue;
        }
        if (match_command(userAnswer, "/info")) {
            cmd_info(command_arg(userAnswer, "/info")); continue;
        }
        if (match_command(userAnswer, "/dump")) {
            cmd_dump(command_arg(userAnswer, "/dump")); continue;
        }
        if (userAnswer == "/exit")    { do_exit(); continue; }
        if (userAnswer == "/system")  {
            std::cout << C_MAGENTA << "[Системный промпт]:\n"
                      << G.sys_prompt << C_RESET << std::endl;
            continue;
        }
        if (match_command(userAnswer, "/voice")) {
            cmd_voice(command_arg(userAnswer, "/voice"));
            continue;
        }
        if (match_command(userAnswer, "/speak")) {
            std::string a = command_arg(userAnswer, "/speak");
            while (!a.empty() && a[0]==' ') a.erase(0,1);
            if (a.empty()) std::cout << "[Использование: /speak <текст>]" << std::endl;
            else voice_speak(a);
            continue;
        }
        if (userAnswer == "/listen") {
            if (!have_termux_api("termux-speech-to-text")) {
                std::cout << C_RED << "[voice: termux-api недоступен]" << C_RESET << std::endl;
                continue;
            }
            std::cout << C_YELLOW << "[voice: слушаю...]" << C_RESET << std::endl;
            std::string rec = voice_recognize();
            if (rec.empty()) {
                ++g_stt_empty_streak;
                if (g_stt_empty_streak >= STT_EMPTY_LIMIT && !g_stt_unavailable_notified) {
                    std::cout << C_RED << "[voice: STT-движок, похоже, недоступен на устройстве "
                              << "(" << g_stt_empty_streak << " пустых подряд). "
                              << "Проверьте: установлен ли движок распознавания речи в системе.]"
                              << C_RESET << std::endl;
                    g_stt_unavailable_notified = true;
                } else {
                    std::cout << C_GRAY << "[voice: не распознано]"
                              << (g_stt_empty_streak > 1
                                      ? " (" + std::to_string(g_stt_empty_streak) + "/"
                                            + std::to_string(STT_EMPTY_LIMIT) + ")"
                                      : std::string())
                              << C_RESET << std::endl;
                }
                continue;
            }
            g_stt_empty_streak = 0;
            std::cout << C_CYAN << "[voice]: " << rec << C_RESET << std::endl;
            if (rec[0] == '/') {
                std::cout << C_GRAY << "[voice: похоже на команду, проигнорировано]"
                          << C_RESET << std::endl;
                continue;
            }
            push_undo_snapshot();
            G.messages.push_back({{"role","user"},{"content", clamp_message_content(rec)}});
            size_t msv = G.messages.size() - 1;
            bool vab = false;
            std::string vc;
            try { vc = do_api_request(vab); } catch (...) { vc = ""; }
            process_response(vc, vab, msv);
            if (G.voice_out && !vab && !vc.empty()) {
                std::string sp = strip_for_tts(vc, G.voice_short);
                if (!sp.empty()) voice_speak(sp);
            }
            continue;
        }
        if (userAnswer == "/retry") {
            int last_assistant = -1;
            for (int i = static_cast<int>(G.messages.size()) - 1; i >= 0; --i) {
                if (G.messages[i].value("role", "") == "assistant") {
                    last_assistant = i;
                    break;
                }
            }
            int last_user = -1;
            for (int i = static_cast<int>(G.messages.size()) - 1; i >= 0; --i) {
                if (G.messages[i].value("role", "") == "user") {
                    last_user = i;
                    break;
                }
            }
            if (last_user < 0) {
                std::cout << C_GRAY << "[Нет пользовательского сообщения для повтора]"
                          << C_RESET << std::endl;
                continue;
            }
            // FIX(1.4.83): не повторять вслепую. Если журнал остался в state=sent,
            // запрос мог дойти до модели и ответ не вернулся — повтор рискует
            // выполнить те же bash-команды второй раз. Спрашиваем явно.
            {
                json ij;
                if (inflight_load(ij) && ij.value("state", std::string()) == "sent") {
                    std::cout << C_YELLOW
                              << "[!] Незавершённый запрос (state=sent): ответ мог быть получен."
                              << C_RESET << "\n"
                              << C_GRAY
                              << "    Повтор отправит тот же текст заново — возможен дубль"
                                 " и повторное выполнение команд."
                              << C_RESET << std::endl;
                    if (ask_yes_no(C_YELLOW "[Повторить всё равно? (y/n | д/н)]: " C_RESET) != 1) {
                        std::cout << C_GREEN << "[Повтор отменён]" << C_RESET << std::endl;
                        continue;
                    }
                }
            }
            push_undo_snapshot();
            if (last_assistant > last_user) {
                // Последний ответ — ассистент: откатываемся до user перед ним
                int user_before = -1;
                for (int i = last_assistant - 1; i >= 0; --i) {
                    if (G.messages[i].value("role", "") == "user") {
                        user_before = i;
                        break;
                    }
                }
                if (user_before >= 0) {
                    G.messages.resize(user_before + 1);
                } else {
                    G.messages.resize(last_assistant);
                }
            } else {
                // Последнее сообщение — user без ответа (например, результат
                // bash, на который модель не ответила): просто повторяем его.
                G.messages.resize(last_user + 1);
            }
            std::cout << C_YELLOW << "[Повтор запроса...]" << C_RESET << std::endl;
            // Fall through к API запросу ниже
        } else if (userAnswer == "/cls") {
            // Только очистка экрана. История и работа чата не трогаются.
            std::cout << "\033[2J\033[H" << std::flush;
            continue;
        } else if (match_command(userAnswer, "/view_sc")) {
            std::string va = command_arg(userAnswer, "/view_sc");
            if (va == "on")       { G.view_sc = true;  save_config();
                std::cout << C_GREEN << "[view_sc: on — полный текст self-check]" << C_RESET << std::endl; }
            else if (va == "off") { G.view_sc = false; save_config();
                std::cout << C_GREEN << "[view_sc: off — только [SC]]" << C_RESET << std::endl; }
            else                  { std::cout << C_YELLOW << "[view_sc: "
                << (G.view_sc ? "on" : "off") << "]" << C_RESET << std::endl; }
        } else if (match_command(userAnswer, "/think")) {
            std::string ta = command_arg(userAnswer, "/think");
            if (ta == "on")       { G.think = true;  save_config();
                std::cout << C_GREEN << "[think: on — монолог виден]" << C_RESET << std::endl; }
            else if (ta == "off") { G.think = false; save_config();
                std::cout << C_GREEN << "[think: off — монолог скрыт]" << C_RESET << std::endl; }
            else                  { std::cout << C_YELLOW << "[think: "
                << (G.think ? "on" : "off") << "]" << C_RESET << std::endl; }
            continue;
        } else if (userAnswer == "/clear") {
            // /clear перечитывает системный промпт с диска (при старте он грузится
            // один раз) — правки system_prompt.txt вступают в силу без перезапуска.
            std::string _sp = load_system_prompt();
            bool _sp_ok = !_sp.empty();
            if (_sp_ok) G.sys_prompt = _sp;
            if (_sp_ok && g_subagent_enabled) G.sys_prompt += subagent_prompt_suffix(G.sub_max_depth, G.sub_max_running, G.sub_max_steps);
            G.messages.clear();
            G.messages.push_back({{"role", "system"}, {"content", G.sys_prompt}});
            G.total_prompt_tokens     = 0;
            G.total_completion_tokens = 0;
            // Очищаем экран терминала
            std::cout << "\033[2J\033[H" << std::flush;
            std::cout << C_BOLD << C_CYAN << "=== Chat CLI ===" << C_RESET << std::endl;

    std::cout << C_YELLOW << "Модель: " << G.model << C_RESET << std::endl;
            if (_sp_ok)
                std::cout << C_GREEN << "[История очищена; промпт перечитан: "
                          << G.sys_prompt.size() << " байт]" << C_RESET << std::endl;
            else
                std::cout << C_YELLOW << "[История очищена; промпт оставлен прежний: "
                          << G.sys_prompt.size() << " байт (файл не прочитан)]" << C_RESET << std::endl;
            continue;
        } else if (match_command(userAnswer, "/delete")) {
            cmd_delete(command_arg(userAnswer, "/delete"));
            continue;
        } else if (match_command(userAnswer, "/file")) {
            cmd_file(command_arg(userAnswer, "/file"));
            continue;
        } else if (match_command(userAnswer, "/img")) {
            cmd_img(command_arg(userAnswer, "/img"));
            continue;
        } else if (match_command(userAnswer, "/models")) {
            cmd_models(command_arg(userAnswer, "/models"));
            continue;
        } else if (match_command(userAnswer, "/model")) {
            std::string arg = command_arg(userAnswer, "/model");
            if (!arg.empty()) {
                if (AVAILABLE_MODELS.empty()) {
                    if (!load_models_cache()) refresh_models_from_api(false, true);
                    if (AVAILABLE_MODELS.empty()) AVAILABLE_MODELS = DEFAULT_MODELS;
                }
                std::string resolved, err;
                int rc = resolve_model_arg(arg, resolved, err);
                if (rc == 1) {
                    G.model = resolved;
                    save_config();
                    std::cout << C_GREEN << "[Модель: " << G.model << "]" << C_RESET << std::endl;
                } else if (rc == 2) {
                    print_models_list(LAST_MODEL_VIEW, true, 1, arg);
                    std::cout << C_YELLOW << "[" << err << ": /model N]" << C_RESET << std::endl;
                } else {
                    std::cerr << C_RED << "[" << err << "]" << C_RESET << std::endl;
                    std::cout << C_GRAY << "  подсказка: /models " << arg
                              << "  или /models refresh" << C_RESET << std::endl;
                }
            } else {
                cmd_model_select();
                save_config();
            }
            continue;
        } else if (match_command(userAnswer, "/temp")) {
            std::string arg = command_arg(userAnswer, "/temp");
            if (!arg.empty()) {
                try {
                    double t = std::stod(arg);
                    if (t >= 0.0 && t <= 2.0) {
                        G.temperature = t;
                        save_config();
                        std::cout << C_YELLOW << "[Температура: " << G.temperature
                                  << "]" << C_RESET << std::endl;
                    } else {
                        std::cerr << C_RED << "[Температура должна быть 0.0–2.0]"
                                  << C_RESET << std::endl;
                    }
                } catch (...) {
                    std::cerr << C_RED << "[Неверное значение]" << C_RESET << std::endl;
                }
            } else {
                std::cout << C_YELLOW << "[Температура: " << G.temperature
                          << "]" << C_RESET << std::endl;
            }
            continue;
        } else if (match_command(userAnswer, "/maxtokens")) {
            std::string arg = command_arg(userAnswer, "/maxtokens");
            if (!arg.empty()) {
                try {
                    int mt = std::stoi(arg);
                    if (mt > 0) {
                        G.max_tokens = mt;
                        save_config();
                        std::cout << C_YELLOW << "[max_tokens: " << G.max_tokens
                                  << "]" << C_RESET << std::endl;
                    } else {
                        std::cerr << C_RED << "[max_tokens должен быть > 0]"
                                  << C_RESET << std::endl;
                    }
                } catch (...) {
                    std::cerr << C_RED << "[Неверное значение]" << C_RESET << std::endl;
                }
            } else {
                std::cout << C_YELLOW << "[max_tokens: " << G.max_tokens
                          << "]" << C_RESET << std::endl;
            }
            continue;
        } else if (match_command(userAnswer, "/reasoning")) {
            cmd_reasoning(command_arg(userAnswer, "/reasoning"));
            continue;
        } else if (userAnswer[0] == '/') {
            std::cerr << C_RED << "[Неизвестная команда: " << userAnswer
                      << ". Введите /help]" << C_RESET << std::endl;
            continue;
        } else {
            push_undo_snapshot();
            {
                json um;
                um["role"] = "user";
                um["content"] = clamp_message_content(userAnswer);
                std::vector<std::string> _imgs;
                extract_img_markers(userAnswer, _imgs);
                if (!_imgs.empty()) um["images"] = _imgs;
                G.messages.push_back(um);
            }
        }

        // ── API запрос ──
        size_t msgs_before = G.messages.size() - 1;
        bool aborted = false;
        std::string content;
        try {
            content = do_api_request(aborted);
        } catch (const std::exception& e) {
            std::cerr << C_RED << "[Ошибка API: " << e.what() << "]" << C_RESET << std::endl;
            content = "";
        } catch (...) {
            std::cerr << C_RED << "[Неизвестная ошибка API]" << C_RESET << std::endl;
            content = "";
        }

        if (g_exit_requested) do_exit();

        process_response(content, aborted, msgs_before);
        if (G.voice_out && !aborted && !content.empty()) {
            std::string sp = strip_for_tts(content, G.voice_short);
            if (!sp.empty()) voice_speak(sp);
        }
        // process_response already autosaves; extra silent save every N msgs
        if (G.history_enabled && G.messages.size() > 2 &&
            (G.messages.size() % HISTORY_SAVE_EVERY == 0)) {
            save_history(true);
        }
    }

    curl_global_cleanup();
    return 0;
}
