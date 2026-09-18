#property copyright "Sn1per"
#property version   "1.0"
#property strict

// A minimal market-metadata bridge. It does not contain strategy, ML, or execution logic.
input string ContextSymbol = "";
input string ExportFile = "sn1per_session_context.json";
input int RefreshSeconds = 1;

string JsonEscape(string value)
  {
   StringReplace(value,"\\","\\\\");
   StringReplace(value,"\"","\\\"");
   return value;
  }

string IsoUtc(datetime value)
  {
   return TimeToString(value,TIME_DATE|TIME_SECONDS) + "Z";
  }

string IsoServer(datetime value)
  {
   return TimeToString(value,TIME_DATE|TIME_SECONDS);
  }

string JsonArrayValue(string value)
  {
   return "[\"" + JsonEscape(value) + "\"]";
  }

void WriteDocument(string document)
  {
   string temporary = ExportFile + ".tmp";
   ResetLastError();
   int handle = FileOpen(temporary,FILE_WRITE|FILE_TXT|FILE_ANSI|FILE_COMMON);
   if(handle == INVALID_HANDLE)
      return;
   FileWriteString(handle,document);
   FileFlush(handle);
   FileClose(handle);
   FileMove(temporary,FILE_COMMON,ExportFile,FILE_REWRITE|FILE_COMMON);
  }

void WriteInvalid(string symbol,string quality,string provenance,datetime queried_utc)
  {
   string document = "{";
   document += "\"symbol\":\"" + JsonEscape(symbol) + "\",";
   document += "\"session_id\":null,";
   document += "\"session_open_utc\":null,";
   document += "\"session_close_utc\":null,";
   document += "\"source\":\"MT5_MQL5_SYMBOL_INFO_SESSION_TRADE\",";
   document += "\"provenance\":\"" + JsonEscape(provenance) + "\",";
   document += "\"quality_flags\":" + JsonArrayValue(quality) + ",";
   document += "\"queried_at_utc\":\"" + IsoUtc(queried_utc) + "\"";
   document += "}";
   WriteDocument(document);
  }

bool SessionBounds(
   const string symbol,
   const MqlDateTime &server_date,
   const datetime server_now,
   int &selected_index,
   datetime &open_server,
   datetime &close_server,
   int &session_count,
   datetime &all_opens[],
   datetime &all_closes[]
)
  {
   datetime day_start = StructToTime(server_date) -
                        server_date.hour*3600 - server_date.min*60 - server_date.sec;
   session_count = 0;
   selected_index = -1;
   for(int index=0; index<64; index++)
     {
      datetime from, to;
      ResetLastError();
      if(!SymbolInfoSessionTrade(symbol,(ENUM_DAY_OF_WEEK)server_date.day_of_week,index,from,to))
         break;
      long from_seconds = (long)(from % 86400);
      long to_seconds = (long)(to % 86400);
      datetime candidate_open = day_start;
      datetime candidate_close = day_start;
      candidate_open += (int)from_seconds;
      candidate_close += (int)to_seconds;
      if(candidate_close <= candidate_open)
         candidate_close += 86400;
      if(candidate_close <= candidate_open || candidate_close-candidate_open > 172800)
         continue;
      session_count++;
      all_opens[session_count-1] = candidate_open;
      all_closes[session_count-1] = candidate_close;
      if(server_now >= candidate_open && server_now <= candidate_close)
        {
         selected_index = index;
         open_server = candidate_open;
         close_server = candidate_close;
        }
     }
   return selected_index >= 0;
  }

void ExportCurrentContext()
  {
   string symbol = StringLen(ContextSymbol) > 0 ? ContextSymbol : _Symbol;
   datetime server_now = TimeTradeServer();
   datetime utc_now = TimeGMT();
   if(server_now <= 0 || utc_now <= 0)
     {
      WriteInvalid(symbol,"invalid:server_or_utc_clock","clock_unavailable",utc_now);
      return;
     }
   long offset_seconds = (long)(server_now - utc_now);
   if(MathAbs((double)offset_seconds) > 86400.0)
     {
      WriteInvalid(symbol,"invalid:server_utc_offset","server_utc_offset_ambiguous",utc_now);
      return;
     }

   MqlDateTime server_date={};
   TimeToStruct(server_now,server_date);
   int session_index, session_count;
   datetime open_server, close_server;
   datetime all_opens[64], all_closes[64];
   bool active = SessionBounds(
      symbol,server_date,server_now,session_index,open_server,close_server,session_count,
      all_opens,all_closes);
   if(!active)
     {
      WriteInvalid(symbol,"missing:active_trade_session","no_active_trade_session",utc_now);
      return;
     }

   datetime open_utc = open_server;
   datetime close_utc = close_server;
   open_utc -= (int)offset_seconds;
   close_utc -= (int)offset_seconds;
   string server_name = AccountInfoString(ACCOUNT_SERVER);
   string session_id = StringFormat(
      "MT5:%s:%04d%02d%02d:%d",
      symbol,server_date.year,server_date.mon,server_date.day,session_index);
   string provenance = StringFormat(
      "server=%s;server_offset_seconds=%d;session_count=%d",
      server_name,(int)offset_seconds,session_count);
   string document = "{";
   document += "\"symbol\":\"" + JsonEscape(symbol) + "\",";
   document += "\"broker_server\":\"" + JsonEscape(server_name) + "\",";
   document += "\"trading_date_server\":\"" +
               StringFormat("%04d-%02d-%02d",server_date.year,server_date.mon,server_date.day) + "\",";
   document += "\"day_of_week\":" + IntegerToString(server_date.day_of_week) + ",";
   document += "\"session_index\":" + IntegerToString(session_index) + ",";
   document += "\"session_id\":\"" + JsonEscape(session_id) + "\",";
   document += "\"session_open_server\":\"" + IsoServer(open_server) + "\",";
   document += "\"session_close_server\":\"" + IsoServer(close_server) + "\",";
   document += "\"session_open_utc\":\"" + IsoUtc(open_utc) + "\",";
   document += "\"session_close_utc\":\"" + IsoUtc(close_utc) + "\",";
   document += "\"server_utc_offset_seconds\":" + IntegerToString((int)offset_seconds) + ",";
   document += "\"queried_at_utc\":\"" + IsoUtc(utc_now) + "\",";
   document += "\"source\":\"MT5_MQL5_SYMBOL_INFO_SESSION_TRADE\",";
   document += "\"provenance\":\"" + JsonEscape(provenance) + "\",";
   document += "\"session_count\":" + IntegerToString(session_count) + ",";
   document += "\"sessions\":[";
   for(int item=0; item<session_count; item++)
     {
      if(item > 0)
         document += ",";
      document += "{\"session_index\":" + IntegerToString(item) + ",";
      document += "\"session_open_server\":\"" + IsoServer(all_opens[item]) + "\",";
      document += "\"session_close_server\":\"" + IsoServer(all_closes[item]) + "\",";
      document += "\"session_open_utc\":\"" + IsoUtc(all_opens[item]-offset_seconds) + "\",";
      document += "\"session_close_utc\":\"" + IsoUtc(all_closes[item]-offset_seconds) + "\"}";
     }
   document += "],";
   document += "\"quality_flags\":[\"valid\"]";
   document += "}";
   WriteDocument(document);
  }

int OnInit()
  {
   EventSetTimer(MathMax(1,RefreshSeconds));
   ExportCurrentContext();
   return INIT_SUCCEEDED;
  }

void OnDeinit(const int reason)
  {
   EventKillTimer();
  }

void OnTimer()
  {
   ExportCurrentContext();
  }
