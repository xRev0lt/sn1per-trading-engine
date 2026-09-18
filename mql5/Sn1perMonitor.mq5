#property copyright "Sn1per"
#property version   "1.0"
#property strict

input string StatusFile = "sn1per_status.json";
input int RefreshSeconds = 2;
input int StaleSeconds = 10;
input int OfflineSeconds = 30;

string g_last_status = "OFFLINE";
string g_last_error = "";
double g_last_heartbeat = 0.0;
string g_last_heartbeat_utc = "";
string g_last_model_id = "";
string g_last_read_path = "";

string Trim(string value)
  {
   StringTrimLeft(value);
   StringTrimRight(value);
   return value;
  }

string JsonRaw(string document,string key)
  {
   string marker = "\"" + key + "\"";
   int position = StringFind(document,marker);
   if(position < 0)
      return "";
   position = StringFind(document,":",position + StringLen(marker));
   if(position < 0)
      return "";
   string value = Trim(StringSubstr(document,position + 1));
   if(StringLen(value) == 0)
      return "";
   if(StringGetCharacter(value,0) == '"')
     {
      int end = StringFind(value,"\"",1);
      return end > 0 ? StringSubstr(value,1,end - 1) : "";
     }
   int comma = StringFind(value,",");
   int brace = StringFind(value,"}");
   int end = StringLen(value);
   if(comma >= 0 && comma < end)
      end = comma;
   if(brace >= 0 && brace < end)
      end = brace;
   return Trim(StringSubstr(value,0,end));
  }

string JsonObject(string document,string key)
  {
   string marker = "\"" + key + "\"";
   int position = StringFind(document,marker);
   if(position < 0)
      return "";
   position = StringFind(document,"{",position + StringLen(marker));
   if(position < 0)
      return "";
   int depth = 0;
   int length = StringLen(document);
   for(int index = position; index < length; index++)
     {
      ushort character = StringGetCharacter(document,index);
      if(character == '{')
         depth++;
      else if(character == '}')
        {
         depth--;
         if(depth == 0)
            return StringSubstr(document,position,index - position + 1);
        }
     }
   return "";
  }

string JsonDisplay(string document,string key)
  {
   string value = JsonRaw(document,key);
   if(StringLen(value) == 0 || value == "null")
      return "n/a";
   return value;
  }

string CurrentDisplay(string document,string key)
  {
   if(g_last_status == "OFFLINE")
      return "n/a";
   return JsonDisplay(document,key);
  }

bool JsonDocumentLooksComplete(string document)
  {
   int length = StringLen(document);
   if(length < 2)
      return false;
   return StringGetCharacter(document,0) == '{'
      && StringGetCharacter(document,length - 1) == '}';
  }

string ReadStatus()
  {
   g_last_read_path = TerminalInfoString(TERMINAL_COMMONDATA_PATH) + "\\Files\\" + StatusFile;
   ResetLastError();
   int handle = FileOpen(StatusFile,FILE_READ|FILE_TXT|FILE_ANSI|FILE_COMMON);
   if(handle == INVALID_HANDLE)
     {
      g_last_error = "status file unavailable";
      return "";
     }
   string document = "";
   while(!FileIsEnding(handle))
      document += FileReadString(handle);
   FileClose(handle);
   return document;
  }

void RefreshPanel()
  {
   string document = ReadStatus();
   if(StringLen(document) == 0)
     {
      g_last_status = "OFFLINE";
      Comment("SN1PER\nRuntime: OFFLINE\nStatus snapshot unavailable");
      return;
     }

   if(!JsonDocumentLooksComplete(document)
      || JsonRaw(document,"status_schema_version") != "status-v1")
     {
      g_last_status = "OFFLINE";
      Comment("SN1PER\nRuntime: OFFLINE\nStatus snapshot malformed");
      return;
     }

   string heartbeat_raw = JsonRaw(document,"heartbeat_epoch");
   if(StringLen(heartbeat_raw) == 0)
      heartbeat_raw = JsonRaw(document,"heartbeat_epoch_utc");
   g_last_heartbeat = StringToDouble(heartbeat_raw);
   string runtime = JsonRaw(document,"runtime_status");
   double current_utc_epoch = (double)TimeGMT();
   if(StringLen(heartbeat_raw) == 0 || heartbeat_raw == "null"
      || g_last_heartbeat <= 0.0
      || g_last_heartbeat > current_utc_epoch + 5.0
      || runtime != "ONLINE")
      g_last_status = "OFFLINE";
   else
     {
      double heartbeat_age = current_utc_epoch - g_last_heartbeat;
      if(heartbeat_age > OfflineSeconds)
         g_last_status = "OFFLINE";
      else if(heartbeat_age > StaleSeconds)
         g_last_status = "STALE";
      else
         g_last_status = "ONLINE";
     }

   string position = JsonObject(document,"position");
   string today = JsonObject(document,"today");
   string learning = JsonObject(document,"learning");
   string promotion = JsonObject(document,"last_promotion");
   g_last_heartbeat_utc = JsonDisplay(document,"heartbeat_utc");
   g_last_model_id = JsonDisplay(document,"active_model_id");
   string state = CurrentDisplay(position,"state");
   string decision = JsonRaw(document,"current_decision");
   if(StringLen(decision) == 0 || decision == "null")
      decision = "UNAVAILABLE";

   string output = "SN1PER\n";
   output += "Runtime: " + g_last_status + "\n";
   output += "Symbol: " + CurrentDisplay(document,"symbol") + "\n";
   output += "ACTIVE model: " + CurrentDisplay(document,"active_model_id") + "\n";
   output += "Maturity: " + CurrentDisplay(document,"model_maturity") + "\n\n";
   output += "MARKET / DECISION\n";
   output += "P LONG: " + CurrentDisplay(document,"p_long") + "\n";
   output += "P SHORT: " + CurrentDisplay(document,"p_short") + "\n";
   output += "Decision: " + decision + "\n\n";
   output += "POSITION\n";
   output += "State: " + state + "\n";
   output += "Side: " + CurrentDisplay(position,"side") + "  Qty: " + CurrentDisplay(position,"quantity") + "\n";
   output += "Entry: " + CurrentDisplay(position,"entry") + "\n";
   output += "TP: " + CurrentDisplay(position,"tp") + "  SL: " + CurrentDisplay(position,"sl") + "\n\n";
   output += "TODAY\n";
   output += "Eligible today (all sessions): " + CurrentDisplay(today,"opportunities") + "\n";
   output += "Entries: " + CurrentDisplay(today,"entries") + "\n";
   output += "Closed trades: " + CurrentDisplay(today,"closed_trades") + "  Open: " + CurrentDisplay(today,"open_positions") + "\n";
   output += "Wins/Losses/BE: " + CurrentDisplay(today,"wins") + "/" + CurrentDisplay(today,"losses") + "/" + CurrentDisplay(today,"breakeven") + "\n";
   output += "Realized points: " + CurrentDisplay(today,"points") + "\n\n";
   output += "Win rate: " + CurrentDisplay(today,"win_rate") + "\n\n";
   string session = JsonObject(document,"session");
   output += "SESSION\n";
   output += "Events: " + CurrentDisplay(session,"observed_events") + "  Ready: " + CurrentDisplay(session,"ready_feature_snapshots") + "\n";
   output += "Predicted: " + CurrentDisplay(session,"successful_predictions") + "  Matured REAL: " + CurrentDisplay(session,"matured_real_examples") + "\n\n";
   output += "LEARNING\n";
   output += "State: " + CurrentDisplay(learning,"state") + "\n";
   output += "Candidate: " + CurrentDisplay(learning,"latest_candidate_id") + "\n";
   output += "REAL examples: " + CurrentDisplay(learning,"real_examples") + "\n";
   output += "Last promotion: " + CurrentDisplay(promotion,"promotion_reason");
   output += "\n\nBRIDGE\n";
   output += "File: " + (StringLen(g_last_read_path) > 0 ? g_last_read_path : "n/a") + "\n";
   output += "Last read heartbeat: " + g_last_heartbeat_utc + "\n";
   output += "Last read model: " + g_last_model_id;
   Comment(output);
  }

int OnInit()
  {
   g_last_read_path = TerminalInfoString(TERMINAL_COMMONDATA_PATH) + "\\Files\\" + StatusFile;
   EventSetTimer(MathMax(1,RefreshSeconds));
   RefreshPanel();
   return INIT_SUCCEEDED;
  }

void OnDeinit(const int reason)
  {
   EventKillTimer();
   Comment("");
  }

void OnTimer()
  {
   RefreshPanel();
  }
