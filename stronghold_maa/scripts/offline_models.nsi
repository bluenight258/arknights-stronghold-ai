Unicode true
RequestExecutionLevel user
ManifestDPIAware true
CRCCheck force
SetCompress off
SetDateSave off
!include "MUI2.nsh"
!include "LogicLib.nsh"

Name "卫戍协议助手 0.8.37 · 离线模型库 R3"
OutFile "StrongholdAI-V0.8.37-Models-R3-Setup-win64.exe"
VIProductVersion "0.8.37.0"
VIAddVersionKey /LANG=2052 "ProductName" "StrongholdMAA Offline Models"
VIAddVersionKey /LANG=2052 "FileDescription" "卫戍协议助手 0.8.37 离线模型库 R3"
VIAddVersionKey /LANG=2052 "FileVersion" "0.8.37"
VIAddVersionKey /LANG=2052 "LegalCopyright" "StrongholdMAA contributors"
ShowInstDetails show
Var Choices
Var Result
Var IsOld

!define MUI_ABORTWARNING
!define MUI_WELCOMEPAGE_TITLE "离线安装 9 个模型包"
!define MUI_WELCOMEPAGE_TEXT "游戏 2.8.01 · Windows x64$\r$\n$\r$\n请先停止托管并退出作战台。下一步选择含启动脚本、runtime 和 stronghold_maa 的程序目录。$\r$\n$\r$\n选 8.3.6.0 按需版会在旁边生成一份 0.8.37 便携版，保留旧目录。原有预设、记录和自定义模型留在旧目录。$\r$\n$\r$\n选 0.8.37 按需版仅安装模型。安装后在「模型库」点击「选用」。全程无需联网。"
!insertmacro MUI_PAGE_WELCOME
!define MUI_DIRECTORYPAGE_TEXT_TOP "请选择已完整解压或安装的程序根目录。8.3.6.0 将在旁边生成新版，请预留 2.2 GB。选择 0.8.37 时直接使用现有模型库。"
!define MUI_DIRECTORYPAGE_TEXT_DESTINATION "已有的卫戍协议助手程序目录"
!define MUI_PAGE_CUSTOMFUNCTION_LEAVE CheckFolder
!insertmacro MUI_PAGE_DIRECTORY
!define MUI_COMPONENTSPAGE_TEXT_TOP "默认全选。也可只勾选阿米娅、复奏或其他需要的模型，共享组件会自动安装。为避免数据冲突，请关闭正在运行的作战台。"
!define MUI_COMPONENTSPAGE_NODESC
!insertmacro MUI_PAGE_COMPONENTS
!insertmacro MUI_PAGE_INSTFILES
!define MUI_FINISHPAGE_TITLE "离线模型安装完成"
!define MUI_FINISHPAGE_TEXT "$Result"
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_LANGUAGE "SimpChinese"

Function .onInit
  StrCpy $Choices ""
  StrCpy $IsOld 0
  StrCpy $Result "安装完成。请打开作战台，在「模型库」点「选用」。"
  StrCmp $INSTDIR "" 0 done
  ReadRegStr $INSTDIR HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\StrongholdMAA-0.8.37-OnDemand" "InstallLocation"
  StrCmp $INSTDIR "" 0 done
  ReadRegStr $INSTDIR HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\StrongholdMAA-8.3.6.0-OnDemand" "InstallLocation"
  StrCmp $INSTDIR "" 0 done
  StrCpy $INSTDIR "$EXEDIR"
done:
FunctionEnd

Function CheckFolder
  IfFileExists "$INSTDIR\runtime\python\python.exe" 0 bad
  IfFileExists "$INSTDIR\stronghold_maa\models.on-demand" 0 bad
  IfFileExists "$INSTDIR\stronghold_maa\agent\model_library.py" 0 bad
  IfFileExists "$INSTDIR\stronghold_maa\VERSION" 0 bad
  ClearErrors
  FileOpen $0 "$INSTDIR\stronghold_maa\VERSION" r
  IfErrors bad
  FileRead $0 $1
  FileClose $0
  StrCpy $2 $1 7
  StrCmp $2 "8.3.6.0" old
  StrCpy $2 $1 6
  StrCmp $2 "0.8.37" current bad
old:
  StrCpy $IsOld 1
  Return
current:
  StrCpy $IsOld 0
  Return
bad:
  MessageBox MB_OK|MB_ICONSTOP "请选择卫戍协议助手 8.3.6.0 或 0.8.37 按需版目录。应能直接看见 runtime、stronghold_maa 和启动脚本。" /SD IDOK
  SetErrorLevel 2
  Abort
FunctionEnd

!macro Choice Caption Key
  Section "${Caption}"
    StrCpy $Choices "$Choices,${Key}"
  SectionEnd
!macroend
!insertmacro Choice "V4 · 阿米娅特化 S62 IT64" "alphaark_carry_v4_amiya"
!insertmacro Choice "V4 · 复奏特化 S54 IT24" "alphaark_carry_v4_bonus"
!insertmacro Choice "MetaV3 · 上限版 + V6.1 兜底版" "unified_metav3"
!insertmacro Choice "AlphaArk · 四策略兜底 V2.3 IT64" "alphaark_carry_v23"
!insertmacro Choice "AlphaArk · 原版 999 层兜底 V2" "alphaark_carry_v2"
!insertmacro Choice "AlphaArk · 原版" "alphaark"
!insertmacro Choice "AlphaArk · 低换位" "alphaark_stable"
!insertmacro Choice "AlphaArk · 血狼" "alphaark_bloodwolf"
!insertmacro Choice "幻雨之秋 · 高叠层 hs-iter5" "alphaark_rain_hs5"

Section -Install
  Call CheckFolder
  StrCmp $Choices "" 0 ready
  MessageBox MB_OK|MB_ICONSTOP "请至少勾选一个模型。" /SD IDOK
  SetErrorLevel 3
  Abort
ready:
  InitPluginsDir
  SetOutPath "$PLUGINSDIR"
  File "integrity.json"
  File "upgrade.zip"
  File "install_offline_models.py"
  SetOutPath "$PLUGINSDIR\assets"
  File "assets\*"
  SetOutPath "$PLUGINSDIR"
  StrCmp $IsOld 1 0 current_only
  DetailPrint "正在读取旧程序并生成新版便携目录，原目录保持不变。"
current_only:
  DetailPrint "正在校验文件、安装所选模型和检查推理接口，请稍候。"
  nsExec::Exec '"$INSTDIR\runtime\python\python.exe" -I -B -X utf8 "$PLUGINSDIR\install_offline_models.py" "$INSTDIR" "$Choices"'
  Pop $0
  StrCpy $Result "未完成安装。请确认已完整解压、程序目录可写且空间充足。"
  IfFileExists "$PLUGINSDIR\result.txt" 0 failed
  FileOpen $1 "$PLUGINSDIR\result.txt" r
  FileReadUTF16LE $1 $Result
  FileClose $1
  StrCmp $0 "0" 0 failed
  DetailPrint "$Result"
  SetErrorLevel 0
  Goto done
failed:
  DetailPrint "$Result"
  MessageBox MB_ICONSTOP|MB_OK "$Result" /SD IDOK
  SetErrorLevel 4
  Abort
done:
SectionEnd
