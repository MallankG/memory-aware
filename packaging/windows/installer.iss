; Installs for the current user, without administrator rights.
; packaging/windows.py passes Version, Bundle (the program folder), Name and maybe Signed.

[Setup]
; Windows recognizes an upgrade by this value, so it must never change after a release.
AppId=memory-aware-engine
AppName=Memory-aware engine
AppVersion={#Version}
AppPublisher=Memory-aware engine project
DefaultDirName={localappdata}\Programs\memory-aware-engine
DisableDirPage=yes
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.22000
ChangesEnvironment=yes
Compression=lzma2
SolidCompression=yes
OutputBaseFilename={#Name}
#ifdef Signed
SignTool=signtool
#endif

[InstallDelete]
; Files of the old version must not mix with the new one.
Type: filesandordirs; Name: "{app}\python"

[Files]
Source: "{#Bundle}\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion

[UninstallDelete]
Type: filesandordirs; Name: "{app}"

[Code]
const
  EnvironmentKey = 'Environment';

function Bin: String;
begin
  Result := ExpandConstant('{app}\bin');
end;

function PathWithoutBin: String;
begin
  if not RegQueryStringValue(HKCU, EnvironmentKey, 'Path', Result) then
    Result := '';
  Result := ';' + Result + ';';
  StringChangeEx(Result, ';' + Bin + ';', ';', True);
  while (Length(Result) > 0) and (Result[1] = ';') do
    Delete(Result, 1, 1);
  while (Length(Result) > 0) and (Result[Length(Result)] = ';') do
    Delete(Result, Length(Result), 1);
end;

procedure SetPath(Value: String);
begin
  RegWriteExpandStringValue(HKCU, EnvironmentKey, 'Path', Value);
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  Others: String;
begin
  if CurStep = ssPostInstall then
  begin
    Others := PathWithoutBin;
    if Others <> '' then
      Others := Others + ';';
    SetPath(Others + Bin);
  end;
end;

function Asked(Option: String): Boolean;
var
  I: Integer;
begin
  Result := False;
  for I := 1 to ParamCount do
    if CompareText(ParamStr(I), Option) = 0 then
      Result := True;
end;

procedure DeleteData(What: String);
var
  Code: Integer;
begin
  if not Exec(ExpandConstant('{app}\python\python.exe'),
              '-I -B "' + ExpandConstant('{app}\user_data.py') + '" ' + What,
              '', SW_HIDE, ewWaitUntilTerminated, Code) or (Code <> 0) then
    SuppressibleMsgBox('Some data could not be deleted.', mbError, MB_OK, IDOK);
end;

{ Models, settings and keys stay unless the user says otherwise. A silent removal takes
  /DELETEMODELS or /DELETEALLDATA. }
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usUninstall then
  begin
    if Asked('/DELETEALLDATA') then
      DeleteData('all')
    else if Asked('/DELETEMODELS') then
      DeleteData('models')
    else if not UninstallSilent then
      if MsgBox('Delete the downloaded models too?', mbConfirmation,
                MB_YESNO or MB_DEFBUTTON2) = IDYES then
        DeleteData('models');
    SetPath(PathWithoutBin);
  end;
end;
