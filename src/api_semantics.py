"""Shared API semantics used by the loader, feature extractor and explainer.

The vocabulary targets Windows user-mode APIs as recorded by Cuckoo/CAPE.
Nothing here executes code; it is a static lookup table.
"""

from __future__ import annotations

from collections import defaultdict

# ---------------------------------------------------------------------------
# API groups (static knowledge, used for IOC extraction and plain-English text)
# ---------------------------------------------------------------------------
FILE_CREATE_APIS: frozenset[str] = frozenset(
    {
        "NtCreateFile",
        "CreateFileW",
        "CreateFileA",
        "CopyFileW",
        "MoveFileWithProgressW",
        "CreateDirectoryW",
    }
)
FILE_WRITE_APIS: frozenset[str] = frozenset(
    {"NtWriteFile", "WriteFile", "SetFileAttributesW", "CryptEncrypt", "BCryptEncrypt"}
)
FILE_DELETE_APIS: frozenset[str] = frozenset(
    {"DeleteFileW", "NtDeleteFile", "MoveFileWithProgressW"}
)
REGISTRY_SET_APIS: frozenset[str] = frozenset(
    {"RegSetValueExW", "RegCreateKeyExW", "NtSetValueKey"}
)
REGISTRY_DELETE_APIS: frozenset[str] = frozenset(
    {"RegDeleteKeyW", "RegDeleteValueW"}
)
NETWORK_DNS_APIS: frozenset[str] = frozenset(
    {"gethostbyname", "DnsQuery_W", "getaddrinfo", "InternetOpenW"}
)
NETWORK_CONNECT_APIS: frozenset[str] = frozenset(
    {"connect", "InternetConnectW", "WinHttpConnect", "WNetAddConnection2W"}
)
NETWORK_HTTP_APIS: frozenset[str] = frozenset(
    {
        "HttpSendRequestW",
        "WinHttpSendRequest",
        "InternetReadFile",
        "URLDownloadToFileW",
        "WinHttpReadData",
    }
)
PROCESS_CREATE_APIS: frozenset[str] = frozenset(
    {
        "CreateProcessW",
        "CreateProcessInternalW",
        "WinExec",
        "ShellExecuteW",
        "CreateServiceW",
    }
)
INJECTION_APIS: frozenset[str] = frozenset(
    {
        "CreateRemoteThread",
        "WriteProcessMemory",
        "VirtualAllocEx",
        "NtMapViewOfSection",
        "SetWindowsHookExW",
        "QueueUserAPC",
    }
)
CRYPTO_APIS: frozenset[str] = frozenset(
    {
        "CryptAcquireContextW",
        "CryptGenKey",
        "CryptEncrypt",
        "CryptDecrypt",
        "CryptExportKey",
        "CryptImportKey",
        "CryptStringToBinaryW",
        "BCryptOpenAlgorithmProvider",
        "BCryptEncrypt",
        "BCryptGenerateSymmetricKey",
    }
)
KEYLOG_APIS: frozenset[str] = frozenset(
    {"GetAsyncKeyState", "SetWindowsHookExW", "GetKeyState", "GetKeyboardState"}
)
SCREENSHOT_APIS: frozenset[str] = frozenset(
    {"BitBlt", "GetDC", "CreateCompatibleDC", "CreateCompatibleBitmap", "ReleaseDC"}
)
CLIPBOARD_APIS: frozenset[str] = frozenset(
    {"OpenClipboard", "GetClipboardData", "CloseClipboard"}
)
DISCOVERY_APIS: frozenset[str] = frozenset(
    {
        "FindFirstFileW",
        "FindNextFileW",
        "GetLogicalDrives",
        "GetDriveTypeW",
        "GetFileAttributesW",
        "GetVolumeInformationW",
        "CreateToolhelp32Snapshot",
        "Process32FirstW",
        "Process32NextW",
        "GetAdaptersInfo",
        "NetShareEnum",
        "GetSystemInfo",
        "GetComputerNameW",
        "GetUserNameW",
    }
)
LATERAL_APIS: frozenset[str] = frozenset(
    {"WNetAddConnection2W", "NetShareEnum"}
)
PERSISTENCE_APIS: frozenset[str] = frozenset(
    {"RegSetValueExW", "RegCreateKeyExW", "CreateServiceW", "StartServiceW"}
)

# Tag -> APIs. A single API can carry several tags (e.g. SetWindowsHookExW).
_TAG_GROUPS: dict[str, frozenset[str]] = {
    "file_create": FILE_CREATE_APIS,
    "file_write": FILE_WRITE_APIS,
    "file_delete": FILE_DELETE_APIS,
    "registry_set": REGISTRY_SET_APIS,
    "registry_delete": REGISTRY_DELETE_APIS,
    "dns": NETWORK_DNS_APIS,
    "connect": NETWORK_CONNECT_APIS,
    "http": NETWORK_HTTP_APIS,
    "process_create": PROCESS_CREATE_APIS,
    "injection": INJECTION_APIS,
    "crypto": CRYPTO_APIS,
    "keylog": KEYLOG_APIS,
    "screenshot": SCREENSHOT_APIS,
    "clipboard": CLIPBOARD_APIS,
    "discovery": DISCOVERY_APIS,
    "lateral": LATERAL_APIS,
    "persistence": PERSISTENCE_APIS,
}

API_TAGS: dict[str, frozenset[str]] = {}
_ACCUMULATOR: dict[str, set[str]] = defaultdict(set)
for _tag, _apis in _TAG_GROUPS.items():
    for _api in _apis:
        _ACCUMULATOR[_api].add(_tag)
API_TAGS = {api: frozenset(tags) for api, tags in _ACCUMULATOR.items()}
API_TAGS_LOWER: dict[str, frozenset[str]] = {k.lower(): v for k, v in API_TAGS.items()}

# Short plain-English explanations, used by the Phase 5 behaviour narrative.
TAG_PHRASES: dict[str, str] = {
    "file_create": "creates files",
    "file_write": "writes or encrypts file content",
    "file_delete": "deletes files or shadow copies",
    "registry_set": "modifies registry values",
    "registry_delete": "deletes registry values",
    "dns": "performs DNS lookups",
    "connect": "opens network connections",
    "http": "sends or downloads HTTP content",
    "process_create": "spawns child processes",
    "injection": "injects code into other processes",
    "crypto": "uses cryptographic APIs",
    "keylog": "captures keystrokes",
    "screenshot": "captures screen content",
    "clipboard": "reads clipboard data",
    "discovery": "enumerates system or file resources",
    "lateral": "probes network shares or remote hosts",
    "persistence": "writes persistence configuration",
}

# Rough mapping from tag -> (feature family, source log type), used in Phase 2.
TAG_SOURCES: dict[str, tuple[str, str]] = {
    "file_create": ("file", "Cuckoo behavior.summary.files / file API calls"),
    "file_write": ("file", "Cuckoo behavior.summary.files / file API calls"),
    "file_delete": ("file", "file API calls / shadow-copy commands"),
    "registry_set": ("registry", "Cuckoo behavior.summary.keys"),
    "registry_delete": ("registry", "registry API calls"),
    "dns": ("network", "Cuckoo network.dns"),
    "connect": ("network", "Cuckoo network.tcp/udp"),
    "http": ("network", "Cuckoo network.http"),
    "process_create": ("process", "Cuckoo behavior.summary.executed_commands"),
    "injection": ("process", "process API calls"),
    "crypto": ("api", "API call sequence"),
    "keylog": ("api", "API call sequence"),
    "screenshot": ("api", "API call sequence"),
    "clipboard": ("api", "API call sequence"),
    "discovery": ("api", "API call sequence"),
    "lateral": ("network", "Cuckoo network / API calls"),
    "persistence": ("registry", "Cuckoo behavior.summary.keys"),
}

CATEGORY_ORDER: tuple[str, ...] = (
    "registry",
    "crypto",
    "file",
    "network",
    "process",
    "ui",
    "system",
)


def tags_for(api: str) -> frozenset[str]:
    """Return the semantic tags for ``api`` (empty set when unknown)."""
    if api in API_TAGS:
        return API_TAGS[api]
    return API_TAGS_LOWER.get(api.lower(), frozenset())


def category_for(api: str) -> str:
    """Map an API name to a coarse Cuckoo-style category."""
    tags = tags_for(api)
    lowered = api.lower()
    if "registry" in tags or lowered.startswith("reg"):
        return "registry"
    if "crypto" in tags:
        return "crypto"
    if tags & {"file_create", "file_write", "file_delete"}:
        return "file"
    if tags & {"dns", "connect", "http", "lateral"} or lowered in {
        "wsastartup",
        "socket",
        "send",
        "recv",
        "bind",
        "listen",
        "accept",
        "select",
        "closesocket",
    }:
        return "network"
    if tags & {"process_create", "injection", "keylog"} or "process" in lowered:
        return "process"
    if tags & {"screenshot", "clipboard"}:
        return "ui"
    return "system"


def behavior_phrase(tag: str) -> str:
    """Plain-English phrase for a semantic tag."""
    return TAG_PHRASES.get(tag, tag.replace("_", " "))
