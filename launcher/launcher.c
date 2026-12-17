/* 야문 AI 문장 판독기 실행기: 같은 폴더의 runtime\pythonw.exe로 app\run_gui.py를 실행한다. */
#define UNICODE
#define _UNICODE
#include <windows.h>
#include <wchar.h>

static void fail(const wchar_t *msg) {
    MessageBoxW(NULL, msg, L"야문 AI 문장 판독기", MB_ICONERROR | MB_OK);
}

int WINAPI wWinMain(HINSTANCE h, HINSTANCE p, PWSTR cmd, int show) {
    wchar_t dir[MAX_PATH * 2], path[32768], buf[32768], py[MAX_PATH * 2], script[MAX_PATH * 2], line[MAX_PATH * 6];
    DWORD n = GetModuleFileNameW(NULL, dir, MAX_PATH * 2);
    if (n == 0) { fail(L"실행 위치를 찾지 못했습니다."); return 1; }
    wchar_t *slash = wcsrchr(dir, L'\\');
    if (slash) *slash = 0;

    swprintf(py, MAX_PATH * 2, L"%ls\\runtime\\pythonw.exe", dir);
    swprintf(script, MAX_PATH * 2, L"%ls\\app\\run_gui.py", dir);
    if (GetFileAttributesW(py) == INVALID_FILE_ATTRIBUTES) {
        fail(L"runtime 폴더가 없습니다.\nzip 파일을 통째로 압축 해제한 뒤 폴더 안의 exe를 실행하세요.");
        return 1;
    }
    if (GetFileAttributesW(script) == INVALID_FILE_ATTRIBUTES) {
        fail(L"app 폴더가 없습니다.\nzip 파일을 통째로 압축 해제한 뒤 폴더 안의 exe를 실행하세요.");
        return 1;
    }
    buf[0] = 0;
    GetEnvironmentVariableW(L"PATH", buf, 32768);
    swprintf(path, 32768,
             L"%ls\\runtime;%ls\\runtime\\Library\\bin;%ls\\runtime\\Library\\mingw-w64\\bin;"
             L"%ls\\runtime\\Library\\usr\\bin;%ls\\runtime\\Scripts;%ls",
             dir, dir, dir, dir, dir, buf);
    SetEnvironmentVariableW(L"PATH", path);
    swprintf(buf, 32768, L"%ls\\runtime\\Library\\lib\\tcl8.6", dir);
    SetEnvironmentVariableW(L"TCL_LIBRARY", buf);
    swprintf(buf, 32768, L"%ls\\runtime\\Library\\lib\\tk8.6", dir);
    SetEnvironmentVariableW(L"TK_LIBRARY", buf);
    SetEnvironmentVariableW(L"PYTHONHOME", NULL);
    SetEnvironmentVariableW(L"PYTHONPATH", NULL);
    SetEnvironmentVariableW(L"PYTHONNOUSERSITE", L"1");
    SetEnvironmentVariableW(L"PYTHONUTF8", L"1");

    swprintf(line, MAX_PATH * 6, L"\"%ls\" \"%ls\"", py, script);
    STARTUPINFOW si; PROCESS_INFORMATION pi;
    ZeroMemory(&si, sizeof(si)); si.cb = sizeof(si);
    ZeroMemory(&pi, sizeof(pi));
    if (!CreateProcessW(py, line, NULL, NULL, FALSE, 0, NULL, dir, &si, &pi)) {
        wchar_t m[512];
        swprintf(m, 512, L"판독기를 시작하지 못했습니다. (오류 번호 %lu)", GetLastError());
        fail(m);
        return 1;
    }
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return 0;
}
