Unicode true
RequestExecutionLevel user
ManifestDPIAware true
CRCCheck force
SetCompressor /SOLID lzma
SetCompressorDictSize 16
SetDatablockOptimize off
SetDateSave off

!include "metadata.nsh"
!include "MUI2.nsh"
!include "LogicLib.nsh"
!include "x64.nsh"

!ifdef ON_DEMAND
    !define APP "卫戍协议助手 V${VERSION} 按需版"
    !define INSTALL_ID "${VERSION}-OnDemand"
    !define FEATURES "Python、桌面控制台和 OCR 资源，决策模型可在「模型库」按需安装"
    !define COMPONENTS "包含单人和联机模式、悬浮窗、抓包组件、OCR 和模型库客户端。"
!else
    !define APP "卫戍协议助手 V${VERSION}"
    !define INSTALL_ID "${VERSION}"
    !define FEATURES "Python、桌面控制台、OCR 资源和模型"
    !define COMPONENTS "包含单人和联机模式、悬浮窗、抓包组件、OCR 与本地模型。"
!endif
!define MENU "$SMPROGRAMS\${APP}"
!define DESKTOP_LINK "$DESKTOP\${APP}.lnk"
!define REGKEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\StrongholdMAA-${INSTALL_ID}"
!define HOME "https://github.com/bluenight258/arknights-stronghold-ai"

Name "${APP}"
OutFile "StrongholdMAA.exe"
InstallDir "$LOCALAPPDATA\Programs\StrongholdMAA\V${INSTALL_ID}"
VIProductVersion "${WIN_VERSION}"
VIAddVersionKey /LANG=2052 "ProductName" "StrongholdMAA"
VIAddVersionKey /LANG=2052 "FileDescription" "${APP} 安装程序"
VIAddVersionKey /LANG=2052 "FileVersion" "${VERSION}"
VIAddVersionKey /LANG=2052 "ProductVersion" "${VERSION}"
VIAddVersionKey /LANG=2052 "LegalCopyright" "StrongholdMAA contributors"
BrandingText "StrongholdMAA"
ShowInstDetails nevershow
ShowUninstDetails nevershow

!define MUI_ICON "stronghold.ico"
!define MUI_UNICON "stronghold.ico"
!define MUI_ABORTWARNING
!define MUI_WELCOMEPAGE_TITLE "安装 ${APP}"
!define MUI_WELCOMEPAGE_TEXT "本工具免费提供，内置 ${FEATURES}。$\r$\n$\r$\n程序仅为当前用户安装。请保留旧版和自己的预设，并选择一个新的空目录。$\r$\n$\r$\n启动抓包时可从开始菜单选择「管理员启动」。本安装程序不会安装抓包驱动。"
!define MUI_FINISHPAGE_TITLE "安装完成"
!define MUI_FINISHPAGE_TEXT "从开始菜单的「${APP}」文件夹启动。首次使用建议先运行「离线自检」。$\r$\n$\r$\n「遇障强制继续」和「识别不清时点详情栏查名」默认开启，可在控制台的「人工接管」中调整。"

!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_COMPONENTS
!define MUI_PAGE_CUSTOMFUNCTION_LEAVE CheckLocation
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "SimpChinese"

Function .onInit
    ${IfNot} ${RunningX64}
        MessageBox MB_ICONSTOP|MB_OK "请在 64 位 Windows 上安装。" /SD IDOK
        SetErrorLevel 1
        Abort
    ${EndIf}
    SetRegView 64
    SetShellVarContext current
    ReadRegStr $0 HKCU "${REGKEY}" "InstallLocation"
    ${If} $0 != ""
    ${AndIf} ${FileExists} "$0\Uninstall.exe"
        MessageBox MB_ICONSTOP|MB_OK "当前用户已安装此版本。如需重装，请先退出助手、备份预设，并从 Windows 的已安装应用中卸载此版本。" /SD IDOK
        SetErrorLevel 1
        Abort
    ${EndIf}
    ${If} ${FileExists} "${MENU}\卫戍协议助手.lnk"
    ${OrIf} ${FileExists} "${MENU}\管理员启动.lnk"
    ${OrIf} ${FileExists} "${MENU}\离线自检.lnk"
    ${OrIf} ${FileExists} "${MENU}\卸载.lnk"
        MessageBox MB_ICONSTOP|MB_OK "开始菜单已存在同名快捷方式，请先确认并移走旧版快捷方式。" /SD IDOK
        SetErrorLevel 1
        Abort
    ${EndIf}
FunctionEnd

; Check again in the section so /S cannot bypass the destination checks.
Function CheckLocation
    StrLen $0 "$INSTDIR"
    ${If} $0 > ${MAX_ROOT}
        MessageBox MB_ICONSTOP|MB_OK "安装路径过长，请选择更短的目录。" /SD IDOK
        SetErrorLevel 1
        Abort
    ${EndIf}
    FindFirst $0 $1 "$INSTDIR\*.*"
    ${DoWhile} $1 != ""
        ${If} $1 != "."
        ${AndIf} $1 != ".."
            FindClose $0
            MessageBox MB_ICONSTOP|MB_OK "为保护已有文件，请选择一个新的空目录。" /SD IDOK
            SetErrorLevel 1
            Abort
        ${EndIf}
        FindNext $0 $1
    ${Loop}
    FindClose $0
    ClearErrors
FunctionEnd

Section "卫戍协议助手与运行环境" Main
    SectionIn RO
    Call CheckLocation
    !include "install.nsh"
    SetOutPath "$INSTDIR"
    File "stronghold.ico"
    WriteUninstaller "$INSTDIR\Uninstall.exe"
    WriteRegStr HKCU "${REGKEY}" "DisplayName" "${APP}"
    WriteRegStr HKCU "${REGKEY}" "DisplayVersion" "${VERSION}"
    WriteRegStr HKCU "${REGKEY}" "Publisher" "StrongholdMAA"
    WriteRegStr HKCU "${REGKEY}" "URLInfoAbout" "${HOME}"
    WriteRegStr HKCU "${REGKEY}" "InstallLocation" "$INSTDIR"
    WriteRegStr HKCU "${REGKEY}" "DisplayIcon" "$INSTDIR\stronghold.ico"
    WriteRegStr HKCU "${REGKEY}" "UninstallString" '"$INSTDIR\Uninstall.exe"'
    WriteRegDWORD HKCU "${REGKEY}" "EstimatedSize" ${INSTALL_KB}
    WriteRegDWORD HKCU "${REGKEY}" "NoModify" 1
    WriteRegDWORD HKCU "${REGKEY}" "NoRepair" 1
    CreateDirectory "${MENU}"
    CreateShortcut "${MENU}\卫戍协议助手.lnk" "$INSTDIR\启动桌面端控制台.bat" "" "$INSTDIR\stronghold.ico"
    CreateShortcut "${MENU}\管理员启动.lnk" "$INSTDIR\启动桌面端控制台(管理员·抓包推荐).bat" "" "$INSTDIR\stronghold.ico"
    CreateShortcut "${MENU}\离线自检.lnk" "$INSTDIR\离线自检.bat" "" "$INSTDIR\stronghold.ico"
    CreateShortcut "${MENU}\卸载.lnk" "$INSTDIR\Uninstall.exe"
SectionEnd

Section "创建桌面快捷方式" Shortcut
    ${IfNot} ${FileExists} "${DESKTOP_LINK}"
        ClearErrors
        CreateShortcut "${DESKTOP_LINK}" "$INSTDIR\启动桌面端控制台.bat" "" "$INSTDIR\stronghold.ico"
        ${IfNot} ${Errors}
            WriteRegDWORD HKCU "${REGKEY}" "DesktopShortcut" 1
        ${EndIf}
    ${EndIf}
SectionEnd

!insertmacro MUI_FUNCTION_DESCRIPTION_BEGIN
    !insertmacro MUI_DESCRIPTION_TEXT ${Main} "${COMPONENTS}"
    !insertmacro MUI_DESCRIPTION_TEXT ${Shortcut} "在当前用户的桌面创建普通启动快捷方式。管理员启动入口位于开始菜单中。"
!insertmacro MUI_FUNCTION_DESCRIPTION_END

Function un.onInit
    SetShellVarContext current
    SetRegView 64
    ReadRegStr $0 HKCU "${REGKEY}" "InstallLocation"
    ${If} $0 != "$INSTDIR"
        MessageBox MB_ICONSTOP|MB_OK "安装位置不匹配，未删除任何文件。" /SD IDOK
        SetErrorLevel 1
        Abort
    ${EndIf}
FunctionEnd

Section "Uninstall"
    ReadRegDWORD $0 HKCU "${REGKEY}" "DesktopShortcut"
    ${If} $0 == 1
        Delete "${DESKTOP_LINK}"
    ${EndIf}
    Delete "${MENU}\卫戍协议助手.lnk"
    Delete "${MENU}\管理员启动.lnk"
    Delete "${MENU}\离线自检.lnk"
    Delete "${MENU}\卸载.lnk"
    RMDir "${MENU}"
    SetOutPath "$TEMP"
    !include "uninstall.nsh"
    Delete "$INSTDIR\stronghold.ico"
    Delete "$INSTDIR\Uninstall.exe"
    RMDir "$INSTDIR"
    DeleteRegKey HKCU "${REGKEY}"
SectionEnd
