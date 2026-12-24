# STOCKAI_PROJECT_CONTEXT — Tài liệu phân tích kỹ thuật toàn hệ thống StockAI

> **Mục đích tài liệu:** Cung cấp bức tranh kỹ thuật chính xác, đầy đủ bằng chứng từ mã nguồn thực tế (`c:\DACN\stock_system\stock_system`) để phục vụ việc biên soạn báo cáo Đồ án Chuyên ngành (5 chương).  
> **Nguyên tắc biên soạn:** Chỉ mô tả những gì tồn tại trong mã nguồn; mọi chức năng đều gắn kèm đường dẫn file và tên hàm/lớp làm bằng chứng; phân biệt rõ **Đã triển khai**, **Chưa hoàn thành / Hạn chế**, và **Dự kiến**; không suy đoán số liệu độ chính xác AI.

---

## 1. Cấu trúc thư mục & Công nghệ thực tế đang sử dụng

### 1.1. Cấu trúc thư mục chính (`c:\DACN\stock_system\stock_system`)

```text
stock_system/
├── app.py                      # Entrypoint Flask + SocketIO, đăng ký 13 blueprints, background price writer
├── config.py                   # Cấu hình biến môi trường, quy tắc giao dịch, nguồn VNStock
├── requirements.txt            # Thư viện cốt lõi (Web, DB, ML, VNStock, Optional Transformers)
├── requirements-dev.txt        # pytest
├── requirements-sentiment.txt  # PyTorch, Transformers, pyvi cho NLP
├── requirements-quant-transformers.txt # Chronos-2, Granite TTM, Reformer cho TimeXer/iTransformer
├── db/                         # Hạ tầng kết nối SQL Server tập trung
│   ├── connection_factory.py   # Nơi duy nhất import pyodbc; phân tách LOCAL / TEST / PRODUCTION
│   ├── errors.py               # Lỗi guard DB test
│   ├── safe_cleanup.py         # Dọn dẹp an toàn
│   ├── test_control_contract.py
│   └── test_provisioning.py
├── Database/                   # Script SQL khởi tạo & kiểm soát schema
│   ├── schema.sql              # 12 bảng lõi + 2 bảng ai_pro_payments/ai_hybrid_forecasts + seed 10 mã CP
│   ├── ai_hybrid_features.sql  # Định nghĩa bảng cho tính năng Hybrid Basic/Pro
│   ├── test_control_schema.sql # Bảng/SP quản trị Test DB
│   └── test_schema_manifest.json
├── models/                     # Tầng truy cập dữ liệu (SQL Server qua pyodbc) & một phần weights NLP
│   ├── user.py                 # UserModel
│   ├── stock.py                # Stock (OHLCV, chuẩn hóa giá, cache, fetch VNStock)
│   ├── portfolio.py            # Portfolio
│   ├── transaction.py          # Transaction
│   ├── alert.py                # Alert
│   ├── watchlist.py            # Watchlist
│   └── sentiment/              # Local NLP weights/configs (financial_en_small, finbert, phobert_finance)
├── routers/                    # 13 Flask Blueprints xử lý HTTP routes
│   ├── auth.py, dashboard.py, stocks.py, charts.py, trade.py, paper_trade.py,
│   ├── portfolio.py, ai.py, alerts.py, watchlist.py, news.py, admin.py, api.py
├── services/                   # Tầng nghiệp vụ & giao dịch nguyên tử (atomic transactions)
│   ├── trading.py              # TradingService (mua/bán thật nội bộ, khóa dòng, idempotency)
│   ├── paper_trading.py        # PaperTradingService (giao dịch mô phỏng, nạp tiền, reset)
│   ├── portfolio_risk.py       # VaR, CVaR, Max Drawdown, Sharpe, Sortino, Calmar
│   ├── portfolio_optimization.py # Tối ưu Mean-Variance (SLSQP) & CVaR (HiGHS LP)
│   ├── ai_forecast.py          # ForecastService (đăng ký gói Pro ảo, lưu/đọc kết quả hybrid)
│   └── pro_readiness.py        # Kiểm tra điều kiện sẵn sàng của chế độ Pro
├── ai/                         # Module Trí tuệ nhân tạo & Kiểm thử ngược
│   ├── predictor.py            # Classic models: LightGBM, XGBoost, Keras Transformer, Hybrid v2
│   ├── indicators.py           # Chỉ báo kỹ thuật (MA, RSI, MACD, BB, ATR, OBV, đặc trưng VN, regime)
│   ├── quant_models.py         # LightGBMQuantile (P10/P50/P90), DLinear (Trend/Seasonal + Ridge)
│   ├── hybrid_forecast.py      # Điều phối Basic & Pro 7 phiên, lọc baseline MAE
│   ├── pro_transformer_fusion.py # Mạng Attention Fusion (PyTorch) kết hợp các mô hình Pro
│   ├── pro_prediction_cache.py # Cache đĩa cho Pro fusion
│   ├── sentiment_direction.py  # Thử nghiệm dự báo hướng +7 phiên kết hợp sentiment
│   ├── financial_english_transformer.py # Transformer tiếng Anh tự huấn luyện
│   ├── backtest.py             # Backtest mô hình Classic
│   ├── quant_backtest.py       # Walk-forward backtest 7 phiên có phí & trượt giá
│   ├── model_adapters/         # Adapter cho Chronos-2, TTM R2.1, TimeXer, iTransformer
│   └── saved_models/           # Model đã huấn luyện (.pkl, .keras) cho một số mã (ACB, BID, FPT, VCB, VHM)
├── utils/                      # Tiện ích dùng chung
│   ├── csrf.py                 # Bảo vệ CSRF
│   ├── idempotency.py          # Sinh/kiểm tra khóa idempotency cho giao dịch
│   ├── helpers.py              # Decorator @login_required, @admin_required, template filters
│   ├── history_cache.py        # Kiểm tra độ tươi dữ liệu lịch sử (is_history_cache_fresh)
│   ├── data_fetcher.py         # Pipeline phụ lấy dữ liệu VNDirect + Yahoo Finance -> CSV (data_cache/)
│   ├── preprocessor.py         # VNStockPreprocessor (chống rò rỉ dữ liệu, RobustScaler)
│   ├── news_crawler.py         # Crawl RSS CafeF & VnExpress + phân tích cảm xúc từ khóa
│   ├── sentiment_fetcher.py    # Crawl/cache tin tức theo mã & căn chỉnh chống look-ahead
│   ├── transformer_sentiment.py# Inference PhoBERT nội bộ
│   ├── financial_text_scoring.py # Chấm điểm văn bản tài chính Anh/Việt
│   └── pro_text_features.py    # Trích xuất đặc trưng văn bản cho chế độ Pro
├── templates/                  # Giao diện Jinja2 HTML (chia theo từng module)
├── static/                     # CSS design-token, favicon.svg, Vanilla JS (charts.js, dashboard.js, trade.js, ...)
├── scripts/                    # 31 script migration, tải model, thu thập dữ liệu, kiểm tra DB
├── tests/                      # 89 file kiểm thử Pytest
└── docs/, reports/             # Tài liệu thiết kế, kế hoạch và báo cáo kiểm thử nội bộ
```

### 1.2. Công nghệ thực tế đang sử dụng (`requirements*.txt`, `templates/base.html`)

| Thành phần | Công nghệ / Thư viện cụ thể | Bằng chứng |
| :--- | :--- | :--- |
| **Backend Web & Realtime** | Python 3.12 (`.venv312`), `Flask==3.0.3`, `Werkzeug==3.0.3`, `flask-socketio==5.3.6` (`async_mode="threading"`) | `requirements.txt`, `app.py` |
| **Frontend** | HTML5/Jinja2, CSS thuần theo biến design-token (`style.css`, `components.css`, `pages.css`, `utilities.css`), Vanilla JS (không dùng React/Vue/jQuery), Bootstrap Icons `1.11.0`, `bootstrap.bundle.min.js` `5.3.2` (chỉ dùng cho JS component như đóng alert), `Chart.js 4.4.1`, `socket.io 4.5.4`, Google Fonts (`Inter`, `IBM Plex Mono`) | `templates/base.html`, `static/js/*.js`, `static/css/*.css` |
| **Cơ sở dữ liệu** | Microsoft SQL Server (kết nối qua `pyodbc>=5.0.0`, ODBC Driver >= 17 cho Local/Test hoặc >= 18.1 cho Production) | `db/connection_factory.py`, `Database/schema.sql` |
| **Xử lý dữ liệu & Tối ưu toán học** | `pandas>=2.0.0`, `numpy>=1.26.0`, `scikit-learn>=1.4.0` (`RobustScaler`, `LedoitWolf`), `scipy` (`scipy.optimize.minimize` SLSQP, `linprog` HiGHS) | `requirements.txt`, `services/portfolio_optimization.py` |
| **Machine Learning & Deep Learning** | `lightgbm>=4.0.0`, `xgboost>=2.0.0`, `tensorflow==2.21.0` (Keras MultiHeadAttention Transformer), `joblib>=1.3.0` | `requirements.txt`, `ai/predictor.py` |
| **Foundation / Research Transformers (Optional)** | `torch==2.11.0`, `transformers==5.24.1`, `accelerate==1.16.0`, `chronos-forecasting==2.3.2`, `granite-tsfm==0.3.12` (TTM R2.1), `reformer-pytorch==1.4.4`, `sentencepiece>=0.2`, `huggingface_hub>=0.24`, `pyvi>=0.1.1` | `requirements.txt`, `requirements-sentiment.txt`, `requirements-quant-transformers.txt` |
| **Nguồn dữ liệu & Crawl tin tức** | `vnstock==6.0.2`, `vnstock-oapi>=0.1.0,<1`, `yfinance>=0.2.40`, `requests>=2.32.0`, `beautifulsoup4>=4.12.0`, `feedparser>=6.0.11`, `pytz>=2024.1` | `requirements.txt`, `models/stock.py`, `utils/news_crawler.py` |
| **Kiểm thử** | `pytest>=8,<10` (89 file trong `tests/`) | `requirements-dev.txt`, `tests/` |

---

## 2. Kiến trúc hệ thống

Hệ thống được thiết kế theo mô hình **Monolithic phân tầng (Layered Architecture)** chạy trên Flask, kết hợp **Socket.IO** cho cập nhật giá realtime và **SQL Server** làm kho lưu trữ trung tâm.

1. **Frontend (`templates/`, `static/`):**
   - Render phía server bằng Jinja2 (`templates/base.html` làm layout khung với sidebar, thẻ tổng tài sản toàn cục qua `@app.context_processor` `inject_global_data()` trong `app.py`).
   - Hỗ trợ Dark/Light mode (`static/js/theme.js` lưu `stockai-theme` vào `localStorage`).
   - Giao tiếp bất đồng bộ qua `fetch()` tới các JSON API nội bộ (`/dashboard/api/history/<symbol>`, `/trade/api/estimate`, `/portfolio/api/risk`, `/portfolio/api/optimization`, `/ai/api/...`, `/charts/api/...`) để vẽ biểu đồ Chart.js (`static/js/charts.js`, `static/js/dashboard.js`) và nhận sự kiện `price_update` qua WebSocket (`socket.io`).

2. **Backend (`app.py`, `routers/`, `services/`, `models/`, `utils/`):**
   - **Tầng Router (`routers/`):** 13 Blueprint tiếp nhận request, kiểm tra phiên đăng nhập (`@login_required` / `@admin_required`), xác thực CSRF (`utils/csrf.py`), chuẩn hóa input và gọi xuống Service/Model.
   - **Tầng Service (`services/`):** Xử lý các nghiệp vụ đòi hỏi tính toàn vẹn giao dịch (ACID) như mua/bán (`TradingService`, `PaperTradingService`), tính toán định lượng rủi ro/tối ưu danh mục (`portfolio_risk.py`, `portfolio_optimization.py`), và điều phối dự báo AI (`ForecastService`, `pro_readiness.py`).
   - **Tầng Model (`models/`):** Đóng gói các câu lệnh SQL thuần (`pyodbc` parameterized queries) cho từng thực thể (`UserModel`, `Stock`, `Portfolio`, `Transaction`, `Alert`, `Watchlist`).

3. **Database (`db/connection_factory.py`, `Database/`):**
   - `db/connection_factory.py` là **điểm duy nhất** trong toàn bộ hệ thống được phép import `pyodbc` (`_odbc_connect`).
   - Áp dụng cơ chế **Fail-closed** dựa trên biến môi trường `STOCKAI_ENV`:
     - `LOCAL`: Chỉ cho phép `localhost\SQLEXPRESS` / DB `StockSystemDB` với Windows Authentication (`LocalConnectionFactory`).
     - `TEST`: Chỉ cho phép DB có tên kết thúc bằng `_Test` (`TestConnectionFactory`).
     - `PRODUCTION`: Yêu cầu ODBC Driver >= 18.1, `Encrypt=Strict`, `TrustServerCertificate=No`, cấm loopback và cấm DB `_Test` (`ProductionConnectionFactory`).

4. **Thành phần AI (`ai/`, `utils/`):**
   - Chia làm 2 nhánh song song:
     - **Nhánh Classic (`ai/predictor.py`):** Dự báo xu hướng tăng/giảm phiên kế tiếp bằng LightGBM, XGBoost, Keras Transformer và tổ hợp Hybrid v2.
     - **Nhánh Quant & Pro (`ai/quant_models.py`, `ai/hybrid_forecast.py`, `ai/pro_transformer_fusion.py`, `ai/model_adapters/*`):** Dự báo lợi suất tích lũy 7 phiên kèm khoảng tin cậy P10/P50/P90, tích hợp NLP tài chính (PhoBERT, FinBERT / Financial English Transformer).

5. **Nguồn dữ liệu chứng khoán (`config.py`, `models/stock.py`, `utils/data_fetcher.py`, `utils/news_crawler.py`):**
   - **Pipeline chính (vào SQL Server):** Sử dụng `vnstock` (`vnstock.Market().equity(symbol).ohlcv(...)`) với nguồn OpenAPI cấu hình qua `VNSTOCK_SOURCE` trong `config.py:get_vnstock_source()` (chỉ nhận `ssi` [mặc định], `dnse`, `fhsc`, `tcbs`; không tự động chuyển nguồn khi lỗi). Dữ liệu giá từ VNStock mặc định tính theo nghìn đồng nên được nhân hệ số `1000` về VND chuẩn (`SOURCE_PRICE_FACTORS` trong `models/stock.py`).
   - **Pipeline phụ (vào CSV `data_cache/`):** `utils/data_fetcher.py` lấy dữ liệu từ VNDirect (`finfo-api.vndirect.com.vn/v4/stock_prices`, `foreigns`) và fallback sang Yahoo Finance (`query1.finance.yahoo.com`, quy đổi múi giờ `Asia/Ho_Chi_Minh`).
   - **Pipeline tin tức:** `utils/news_crawler.py` crawl RSS CafeF & VnExpress; `utils/sentiment_fetcher.py` crawl thêm CafeF theo mã và FireAnt API (`fireant.vn/api/post/search`).

6. **Luồng trao đổi dữ liệu tổng quát:**
   ```text
   [VNStock 6 OpenAPI / RSS / FireAnt]
          │  (fetch & normalize ×1000 VND)
          ▼
   [models/stock.py & routers/news.py] ──► [SQL Server: stocks, price_history, market_news]
          │                                         ▲
          │ (Background writer mỗi 300s             │ (Đọc/Ghi giao dịch ACID,
          │  nếu bật STOCKAI_ENABLE_PRICE_WRITER)   │  Portfolio, Users, AI cache)
          ▼                                         ▼
   [Socket.IO 'price_update']              [routers/ & services/ & ai/]
          │                                         │
          └──────────────► [Trình duyệt: Jinja2 + Chart.js + Vanilla JS] ◄──┘
   ```

---

## 3. Liệt kê toàn bộ chức năng đã triển khai

### 3.1. Đăng ký, đăng nhập, hồ sơ (`routers/auth.py`, `models/user.py`)
- **Đã triển khai:**
  - Đăng nhập (`login()` `/login`): Xác thực qua `UserModel.authenticate()`, xóa session cũ chống session fixation (`session.clear()`), thông báo lỗi chung (`INVALID_LOGIN_MESSAGE`), trả mã 503 nếu DB lỗi.
  - Đăng ký (`register()` `/register`): Kiểm tra độ dài `username >= 3`, `password >= 6`, khớp mật khẩu, kiểm tra trùng `username_exists()` / `email_exists()`, tạo tài khoản với số dư mặc định `DEFAULT_CASH = 100,000,000` và `DEFAULT_PAPER_CASH = 100,000,000` qua `UserModel.create_user()`.
  - Đăng xuất (`logout()` `/logout`).
  - Hồ sơ cá nhân (`profile()` `/profile`): Xem thông tin (`get_user_by_id_strict`), cập nhật hồ sơ (`action="update_profile"` -> `UserModel.update_profile`), đổi mật khẩu (`action="change_password"` -> `verify_password` + `UserModel.change_password`).

### 3.2. Dashboard (`routers/dashboard.py`, `static/js/dashboard.js`)
- **Đã triển khai:**
  - Trang tổng quan (`index()` `/dashboard` + `build_dashboard_context()`): Tổng tài sản (`UserModel.get_user_assets`), tóm tắt danh mục & lãi/lỗ phiên (`Portfolio.summary`, `_compute_day_pnl`), tỷ trọng phân bổ tài sản (`_compute_allocation`), biểu đồ cột lãi/lỗ (`_build_pnl_bars`), độ rộng thị trường (`_compute_market_breadth`), trạng thái giờ giao dịch VN & độ tươi dữ liệu (`_market_status`, `_compute_freshness`), cảnh báo bất thường thang giá (`0 < price < 1000`), dự báo AI mới nhất (`Stock.get_latest_prediction`, `_build_prediction_context`), giao dịch gần đây (`Transaction.get_recent`), watchlist (`Watchlist.get_by_user`), và snapshot rủi ro danh mục (`calculate_holdings_risk_snapshot`).
  - API lịch sử cho biểu đồ Dashboard (`api_history()` `/dashboard/api/history/<symbol>`): Trả OHLCV + chỉ báo kỹ thuật (`compute_indicators`, `df_to_chart_data`) ở chế độ chỉ đọc.
- **Dự kiến (chưa triển khai):** `Database/schema.sql` có ghi chú bảng `portfolio_snapshots(user_id, snapshot_date, total_value)` để vẽ đường cong vốn (equity curve) cho phase sau, hiện chưa triển khai.

### 3.3. Danh sách và so sánh cổ phiếu (`routers/stocks.py`, `routers/charts.py`, `routers/api.py`)
- **Đã triển khai:**
  - Danh sách cổ phiếu (`stocks.py:index()` `/stocks`): Lọc theo từ khóa `q`, sàn `exchange`, ngành `sector`, chiều biến động `change`.
  - Chi tiết cổ phiếu (`stocks.py:detail()` `/stock/<symbol>`): Thông tin cơ bản, giá, trạng thái watchlist (`Watchlist.is_watching`).
  - Cập nhật giá batch (`stocks.py:api_refresh()` `/api/refresh`): Lấy giá realtime theo lô 10 mã qua `Stock.fetch_realtime_batch_with_errors`, cập nhật bảng `stocks` và `price_history`.
  - So sánh đa cổ phiếu (`charts.py:compare()` `/charts/compare`): So sánh chuỗi giá đóng cửa tối đa 5 mã.
  - API so sánh 2 mã (`api.py:compare()` `/api/compare`) và tìm kiếm autocomplete (`api.py:search_stock()` `/api/search_stock`).
- **Hạn chế nhỏ:** `api.py:_serialize_stock()` dùng `shares_map` hardcode cho 18 mã (mặc định `1_000_000_000` cổ phiếu cho mã khác) để ước tính `market_cap` nếu DB bằng 0, và tham chiếu trường `revenue` vốn không có cột trong bảng `stocks` (luôn trả `0`).

### 3.4. Phân tích kỹ thuật (`routers/charts.py`, `ai/indicators.py`, `static/js/charts.js`)
- **Đã triển khai:**
  - Trang biểu đồ kỹ thuật (`charts.py:index()` `/charts/`), API dữ liệu (`api_data()` `/charts/api/data/<symbol>`), API tín hiệu (`api_signal()` `/charts/api/signal/<symbol>`).
  - Tính toàn bộ chỉ báo trong `ai/indicators.py` (`compute_indicators`, `get_signal`): MA5/10/20/50/200, EMA12/26, RSI(14) theo Wilder, MACD(12,26,9), Bollinger Bands(20, 2σ), ATR(14), Stochastic(14,3), OBV, khối lượng trung bình 20 phiên.
  - Vẽ biểu đồ giá + MA + Bollinger Bands, Volume, RSI, MACD bằng Chart.js (`buildPriceChart`, `buildVolumeChart`, `buildRsiChart`, `buildMacdChart`).

### 3.5. Giao dịch mua bán (`routers/trade.py`, `services/trading.py`, `models/transaction.py`)
- **Đã triển khai:**
  - Trang đặt lệnh (`trade.py:index()` `/trade`), API ước tính lệnh (`trade.py:estimate()` `/trade/api/estimate`), đặt lệnh mua (`POST /buy`) và bán (`POST /sell`).
  - Kiểm tra hợp lệ số lượng nguyên dương, mã cổ phiếu, số dư tiền mặt (`BUY`) / số lượng nắm giữ (`SELL`), tính phí 0.15% (`Config.BUY_FEE_RATE`, `Config.SELL_FEE_RATE`), cảnh báo lô lẻ (`LOT_SIZE = 100` — chỉ cảnh báo, vẫn cho khớp).
  - Chống gửi trùng lệnh (Idempotency) qua bảng `trade_idempotency` và `utils/idempotency.py`; khóa dòng bi quan (`UPDLOCK, HOLDLOCK`) và tự động retry khi deadlock SQL Server (`1205`).
- **Lưu ý quan trọng:** Đây là **giao dịch giả lập nội bộ trên SQL Server**, không kết nối sàn/CTCK (chi tiết ở Mục 7).

### 3.6. Danh mục đầu tư (`routers/portfolio.py`, `models/portfolio.py`, `models/user.py`)
- **Đã triển khai:**
  - Xem danh mục nắm giữ (`portfolio.py:index()` `/portfolio`): Hiển thị số lượng, giá vốn trung bình (`avg_cost`), tổng vốn đầu tư, giá trị thị trường, lãi/lỗ chưa thực hiện (`unrealized_pnl`, `pnl_pct`).
  - Lịch sử giao dịch thật (`portfolio.py:history()` `/portfolio/history`).
- **Chưa triển khai:** Không lưu trữ riêng lãi/lỗ đã thực hiện (`realized_pnl`) cho từng giao dịch bán trong bảng `transactions` hay `portfolio`.

### 3.7. Phân tích rủi ro (`services/portfolio_risk.py`, `routers/portfolio.py`)
- **Đã triển khai:**
  - API phân tích rủi ro (`portfolio.py:api_risk()` `/portfolio/api/risk`) và hàm `calculate_holdings_risk_snapshot()`, `calculate_risk_metrics()`.
  - Các chỉ số tính được: **VaR** (Historical 95%), **CVaR / Expected Shortfall**, **Max Drawdown**, **Sharpe Ratio**, **Sortino Ratio**, **Calmar Ratio**.
- **Chưa triển khai:** Không tính **Beta** và không trả về chỉ số **Volatility** đứng riêng trong `calculate_risk_metrics()`.

### 3.8. Mean-Variance và CVaR (`services/portfolio_optimization.py`, `routers/portfolio.py`)
- **Đã triển khai:**
  - API tối ưu tỷ trọng (`portfolio.py:api_optimization()` `/portfolio/api/optimization`) gọi `optimize_portfolio()`.
  - Hỗ trợ 2 phương pháp: **Mean-Variance** (`optimize_mean_variance` dùng hiệp phương sai co rút Ledoit-Wolf + `scipy.optimize.minimize` SLSQP) và **CVaR Optimization** (`optimize_cvar` dùng quy hoạch tuyến tính Rockafellar-Uryasev qua `scipy.optimize.linprog` HiGHS).
  - Ràng buộc: Long-only (`w >= 0`), tổng tỷ trọng `= 1.0`, tỷ trọng tối đa mỗi mã `DEFAULT_MAX_WEIGHT = 0.50`, tối thiểu 2 mã và 30 phiên dữ liệu chung; chỉ mang tính nghiên cứu/gợi ý (không tự động đặt lệnh).

### 3.9. Paper Trading (`routers/paper_trade.py`, `services/paper_trading.py`)
- **Đã triển khai:**
  - Trang giao dịch ảo (`paper_trade.py:index()` `/paper`), mua/bán ảo (`POST /paper/buy`, `POST /paper/sell`), nạp thêm tiền ảo (`POST /paper/deposit`, giới hạn 10–500 triệu/lần, trần 2 tỷ), xem lịch sử (`GET /paper/history`), và reset tài khoản ảo về 100 triệu (`POST /paper/reset`).
  - Dùng chung bảng `transactions` và `portfolio` với cờ `is_paper = 1`. Tiền mặt khả dụng được tính động từ `users.paper_balance` cộng dòng tiền mua/bán ảo trừ phí đăng ký AI Pro (`ai_pro_payments`).

### 3.10. Dự báo AI (`routers/ai.py`, `services/ai_forecast.py`, `ai/*`)
- **Đã triển khai:**
  - Workspace AI (`/ai`, `/ai/predict`), dự báo Classic (`POST /ai/api/predict`), dự báo Quant/Hybrid Basic & Pro (`POST /ai/api/hybrid/predict`, `GET /ai/api/hybrid/preview/<symbol>`), kích hoạt gói Pro bằng tiền ảo (`POST /ai/api/pro/activate`, phí `100,000` đ/tháng trừ vào tiền paper trading), lịch sử dự báo (`GET /ai/history`), backtest Classic (`POST /ai/backtest`), backtest Walk-Forward Quant (`POST /ai/api/quant/backtest`), phân tích hướng kết hợp tin tức (`POST /ai/api/sentiment/direction`).

### 3.11. Watchlist và cảnh báo (`routers/watchlist.py`, `routers/alerts.py`, `models/watchlist.py`, `models/alert.py`)
- **Đã triển khai:**
  - Watchlist (`/watchlist/`, `/watchlist/add`, `/watchlist/remove`): Thêm/xóa mã quan tâm kèm ghi chú. (Có thêm route trùng lặp `/alerts/watchlist/add` và `/alerts/watchlist/remove` trong `alerts.py`).
  - Cảnh báo giá (`/alerts/`, `/alerts/create`, `/alerts/delete/<id>`, `/alerts/api/check`): Hỗ trợ 2 loại `PRICE_ABOVE` và `PRICE_BELOW`.
- **Chưa hoàn thành / Hạn chế:**
  - Loại cảnh báo theo % biến động (`CHANGE_PCT`) đã bị loại bỏ/chặn do schema DB không hỗ trợ.
  - Endpoint `alerts.py:api_check()` chỉ kiểm tra trên bộ nhớ và trả JSON `{triggered, count}`, **chưa cập nhật** trạng thái `is_triggered = 1` / `triggered_at` xuống bảng `alerts` và chưa có cơ chế đẩy thông báo tự động.

### 3.12. Tin tức (`routers/news.py`, `utils/news_crawler.py`, `utils/sentiment_fetcher.py`)
- **Đã triển khai:**
  - Trang tin tức (`news.py:index()` `/news`): Tự động crawl RSS CafeF & VnExpress (`fetch_all_news`), lọc trùng URL, chấm điểm cảm xúc bằng từ khóa (`analyze_news_sentiment`), lưu vào bảng `market_news` và phân trang 10 tin/trang.
  - Marquee tin tức (`news.py:api_ticker()` `/api/news/ticker`): Trả top 10 tin mới nhất kèm nhãn cảm xúc.
- **Chưa hoàn thành / Lưu ý:**
  - `news.py` đang gán cứng `news_type = 'COMPANY'` và để `stock_symbol = NULL` khi lưu `market_news`, chưa tận dụng bảng `stock_news` trên giao diện `/news` (bảng `stock_news` hiện dùng cho pipeline sentiment AI).
  - Bảng `market_sentiment` đã có trong `Database/schema.sql` nhưng **chưa có module Python nào đọc/ghi**.

### 3.13. Quản trị hệ thống (`routers/admin.py`)
- **Đã triển khai:** Dashboard thống kê (`/admin/`), quản lý khóa/mở khóa người dùng (`/admin/users`), thêm/sửa/xóa an toàn cổ phiếu (`/admin/stocks`), xem toàn bộ giao dịch (`/admin/transactions`), báo cáo thống kê khối lượng (`/admin/reports`).

---

## 4. Phân tích kỹ phần AI

### 4.1. Các mô hình thực sự được sử dụng

#### A. Nhánh Classic — Dự báo hướng 1 phiên kế tiếp (`ai/predictor.py`)
1. **LightGBM (`LGBMClassifier`)** — `predict_lgbm()`: 300 cây, `learning_rate=0.03`, `max_depth=4`, `class_weight="balanced"`. Lưu tại `ai/saved_models/{symbol}_lgbm.pkl`.
2. **XGBoost (`XGBClassifier`)** — `predict_xgboost()`: 200 cây, `max_depth=4`, `learning_rate=0.05`, `scale_pos_weight`. **Optional/Fallback:** nếu thiếu `xgboost`, tự động fallback về `predict_lgbm()`. Lưu tại `{symbol}_xgb.pkl`.
3. **Keras/TensorFlow Time-Series Transformer** — `_build_transformer_model()`, `predict_transformer()`: 2 lớp `TransformerBlock` (`MultiHeadAttention`, `d_model=64`, `n_heads=4`, `ff_dim=128`, `dropout=0.3`), Positional Encoding dạng sin/cos, `GlobalAveragePooling1D`, đầu ra `sigmoid`. **Optional/Fallback:** nếu thiếu `tensorflow`, fallback về `predict_lgbm()`. Lưu tại `{symbol}_transformer.keras` và `_scaler.pkl`.
4. **Hybrid v2 Ensemble** — `run_ensemble()`: Chạy song song 3 mô hình trên qua `ThreadPoolExecutor(max_workers=3)`.
   *(Ghi chú: trong `run_prediction()`, tên `"RandomForest"` được map sang `predict_lgbm` và `"LSTM"` được map sang `predict_transformer` để tương thích ngược).*

#### B. Nhánh Quant & Pro — Dự báo lợi suất tích lũy 7 phiên (`ai/quant_models.py`, `ai/model_adapters/*`)
1. **LightGBM Quantile (`LGBMRegressor`)** — `forecast_lightgbm_quantile()`: Huấn luyện 3 mô hình quantile riêng biệt cho phân vị `(0.1, 0.5, 0.9)` (`n_estimators=80`, `lr=0.035`, `max_depth=3`, `num_leaves=7`). Có biến thể `LightGBMQuantile+Sentiment` (yêu cầu `>= 20` phiên có dữ liệu cảm xúc).
2. **DLinear** — `forecast_dlinear()`: Phân rã chuỗi giá thành thành phần xu hướng (Trend) và mùa vụ (Seasonal) bằng trung bình trượt cửa sổ 5 (`_dlinear_decompose`), giải hồi quy Ridge dạng đóng (`_ridge_predict`, `penalty=1e-4`), ước lượng P10/P50/P90 từ phần dư thực nghiệm. Luôn chạy được chỉ với NumPy/pandas.
3. **Chronos-2 (Optional Adapter)** — `ai/model_adapters/chronos2.py` (`forecast_chronos2`): Load `Chronos2Pipeline.from_pretrained(..., local_files_only=True)` từ `STOCKAI_CHRONOS2_MODEL_PATH` hoặc `models/chronos-2`. Hỗ trợ truyền `vi_finance_score` và `vi_finance_count` qua `past_covariates` (`vietnamese_finance=True`).
4. **TinyTimeMixer R2.1 — TTM (Optional Adapter)** — `ai/model_adapters/ttm.py` (`forecast_ttm`): Load `TinyTimeMixerForPrediction` (IBM Granite R2.1) từ `STOCKAI_TTM_MODEL_PATH` hoặc `models/ttm-daily-r21`. Yêu cầu `>= 513` phiên giá đóng cửa (`context=512` log-returns). Chỉ xuất dự báo điểm (`interval_method="point_forecast_no_interval"`).
5. **TimeXer & iTransformer (Optional Adapters)** — `ai/model_adapters/research_transformers.py`: Nạp động mã nguồn upstream `TimeXer.py` / `iTransformer.py` (qua `STOCKAI_TIMEXER_SOURCE` / `STOCKAI_ITRANSFORMER_SOURCE`), yêu cầu `torch` + `reformer_pytorch`. Huấn luyện cục bộ theo từng fold (`_EPOCHS=2`, `d_model=32`, `n_heads=4`, `AdamW`, `MSELoss`) và hiệu chỉnh khoảng P10/P50/P90 bằng phần dư trên tập validation theo thời gian.

#### C. Nhánh NLP / Chấm điểm văn bản tài chính
- **PhoBERT (`utils/transformer_sentiment.py`):** Load model cục bộ `mnguyn11/phobert-stock-sentiment-PTDLW` (`models/sentiment/phobert_finance`, `local_files_only=True`), kết hợp `pyvi.ViTokenizer`. Nếu thiếu weights, `utils/sentiment_fetcher.py` fallback sang từ điển cảm xúc tài chính tiếng Việt (`_score_text()`).
- **Financial English Transformer (`ai/financial_english_transformer.py`):** Mạng `TransformerEncoder` PyTorch 2 lớp (`MAX_LENGTH=64`, `d_model=64`, `n_heads=4`) tại `models/sentiment/financial_en_small` (`vocab.json`, `weights.pt`). Nếu thiếu, `utils/financial_text_scoring.py` fallback sang FinBERT/EN model (`models/sentiment/financial_en`).

### 4.2. Dữ liệu đầu vào & Cách xử lý dữ liệu
- **Chỉ báo kỹ thuật (`ai/indicators.py` — `prepare_history`, `compute_indicators`):**
  - 29 đặc trưng `FEATURE_COLS` cho Classic (`ai/predictor.py`): lợi suất, MA5/10/20/50/200, EMA12/26, RSI(14), MACD, Bollinger Bands (`bb_pct`, `bb_width`), ATR(14), Stochastic (`stoch_k`, `stoch_d`), OBV, tỷ lệ khối lượng `vol_ratio`, và đặc trưng đặc thù VN (`ceiling`, `floor`, `dist_to_ceiling`, `dist_to_floor`, `ceiling_streak`, dòng tiền khối ngoại nếu có).
  - Nhận diện trạng thái thị trường (`detect_regime`): phân loại `"uptrend"`, `"downtrend"`, `"sideway"`, `"volatile"` (`atr_pct > 3.0`), `"unknown"`.
- **Chống rò rỉ dữ liệu & Chuẩn hóa (`utils/preprocessor.py`, `utils/sentiment_fetcher.py`):**
  - `VNStockPreprocessor` loại bỏ các cột rò rỉ (`LEAKAGE_FEATURES`: OHLC thô, MA/ATR/OBV chưa chuẩn hóa), chia tập train/test theo thứ tự thời gian có `gap_days=1`, chỉ fit `RobustScaler(quantile_range=(5, 95))` trên tập train.
  - Tin tức ngày `T` được gán sang phiên giao dịch `T+1` (`_assign_trading_date`, `searchsorted(..., side="right")` trong `merge_sentiment_with_price`) để đảm bảo không dùng thông tin tương lai (anti-look-ahead).
  - `ai/quant_models.py` dùng `20` log-returns gần nhất + log-returns tích lũy 5/10/20 phiên + độ lệch chuẩn 20 phiên (+ 8 cột cảm xúc nếu bật).
  - `ai/model_adapters/research_transformers.py` dùng chuỗi dài `_SEQUENCE_LENGTH = 64` chuẩn hóa z-score trên tập train; `TTM` dùng cửa sổ `512` log-returns chuẩn hóa z-score.

### 4.3. Cách dự báo 7 phiên
- **Nhánh Quant & Pro (`ai/quant_models.py`, `chronos2.py`):** Dự báo **trực tiếp** lợi suất tích lũy 7 phiên (`close[t + 7] / close[t] - 1.0`, `HORIZON_SESSIONS = 7`) ở các phân vị P10, P50, P90.
- **Nhánh TTM, TimeXer, iTransformer:** Dự báo chuỗi 7 bước log-return (`pred_len = 7`) rồi cộng gộp qua `expm1` để ra lợi suất tích lũy 7 phiên.
- **Nhánh Classic (`ai/predictor.py`):** Mô hình chỉ học phân loại nhị phân **1 phiên kế tiếp** (`next_close > close`). Ngày dự báo tương lai bỏ qua cuối tuần và `VN_HOLIDAYS`; biên độ giá 7 phiên (`price_range_up`, `price_range_down`) được ước lượng heuristic bằng `last_price ± atr * days_ahead * 0.5`.

### 4.4. Cách kết hợp kết quả và trọng số
1. **Classic Hybrid v2 (`ai/predictor.py:run_ensemble`):**
   - Trọng số từng mô hình: `final_weight = max(acc - 50, 0.5) * (0.5 + abs(prob - 0.5)) * regime_boost` (nhân `0.6` nếu mô hình phải dùng fallback).
   - `REGIME_BOOST`: `uptrend`/`downtrend` ưu tiên `Transformer: 1.3`; `sideway` ưu tiên `LightGBM: 1.3, XGBoost: 1.1, Transformer: 0.9`; `volatile` ưu tiên `XGBoost: 1.2, LightGBM: 0.9`.
   - **Cơ chế phủ quyết (Veto):** Nếu 3 mô hình chia đều `1 MUA / 1 BÁN / 1 GIỮ`, ép `weighted_prob = 0.5` (`HOLD`); nếu xung đột cực đoan (`>0.80` và `<0.20`), giảm một nửa độ lệch khỏi `0.5`.
2. **Quant Hybrid Basic (`ai/hybrid_forecast.py:forecast_hybrid`, `_aggregate`):**
   - Chạy `LightGBM` và `DLinear`. Kiểm tra trên `CHECK_ORIGINS = 4` gốc thời gian 7 phiên không chồng lấn; loại bỏ mô hình có `mae > 1.25 * baseline_mae` (`MAX_RELATIVE_MAE = 1.25`). Các mô hình đạt chuẩn được kết hợp với **trọng số bằng nhau (`1.0`)**.
3. **Quant Hybrid Pro (`ai/pro_transformer_fusion.py:forecast_pro`, `_fit_attention`):**
   - Đánh giá tối đa 6 chuyên gia (`LightGBM`, `DLinear`, `Chronos-2`, `TimeXer`, `iTransformer`, `TTM`) trên `ORIGINS = 32` gốc thời gian (16 train / 8 validation / 8 test), lọc bỏ mô hình có `mae > 1.25 * baseline_mae` trên tập train.
   - Huấn luyện mạng `Fusion` (`TransformerEncoderLayer(d_model=16, nhead=2, dim_feedforward=32)` trên các đặc trưng dự báo, độ rộng khoảng P90-P10, xác suất tăng, độ biến động và ngữ cảnh văn bản Việt/Anh) trong 40 bước `AdamW` để sinh trọng số `softmax`.
   - **Cổng kiểm soát chất lượng (Acceptance Gate):** Chỉ sử dụng trọng số Attention nếu `learned_mae <= equal_mae` trên tập validation **VÀ** `test_attention_mae <= test_equal_mae` trên tập test độc lập. Nếu không đạt, hệ thống tự động hạ về **trọng số đều (equal weights)**, gán `confidence = "Thấp"` và `signal = "GIỮ / QUAN SÁT"`.

### 4.5. Sự khác nhau giữa chế độ Cơ bản (Basic) và Pro

| Tiêu chí | Chế độ Cơ bản (Basic) | Chế độ Pro |
| :--- | :--- | :--- |
| **Điều kiện truy cập** (`routers/ai.py`, `services/ai_forecast.py`) | Miễn phí (có API preview công khai cho người đăng nhập `/ai/api/hybrid/preview/<symbol>`) | Yêu cầu gói kích hoạt ảo (`ForecastService.activate`, phí `PRO_MONTHLY_FEE = 100,000` trừ vào tiền Paper Trading, lưu ở `ai_pro_payments`) |
| **Kiểm tra sẵn sàng** (`services/pro_readiness.py`) | Chỉ cần lịch sử gần đây và `>= 120` phiên | `pro_readiness(symbol)` kiểm tra đủ `torch`, `chronos`, `reformer_pytorch`, weights `Chronos-2`, source `TimeXer`, `>= 344` phiên giá (`120 + 32*7`), `>= 20` phiên tin tiếng Việt & `>= 8` phiên tin tiếng Anh |
| **Mô hình tham gia** (`ai/hybrid_forecast.py`) | `LightGBM`, `DLinear` | `LightGBM`, `DLinear`, `Chronos-2` (kèm ngữ cảnh Việt), `TimeXer` (Anh), `iTransformer` (Việt+Anh), `TTM` |
| **Đặc trưng văn bản** (`utils/pro_text_features.py`) | Không dùng trong hybrid basic | Nạp `sentiment_cache/{SYMBOL}_pro_financial.json` (`phobert-finance` + `pyvi` và `financial-en`) |
| **Số gốc đánh giá** | `CHECK_ORIGINS = 4` | `ORIGINS = 32` (16 train / 8 val / 8 test) |
| **Cách tổng hợp** | Trung bình đều (`_aggregate`) | Mạng `Fusion` Attention Transformer (có fallback về trung bình đều) |
| **Cache** (`ai/pro_prediction_cache.py`) | LRU trong RAM (tối đa 32 mục, TTL 3600s) | LRU trong RAM + cache đĩa JSON tại `data_cache/pro_fusion/` gắn mã băm cấu hình `configuration_digest()` |

### 4.6. Cách đánh giá mô hình
- **Classic Backtest (`ai/backtest.py:run_backtest`):** Chia đơn theo ngày (`date < start_date` train, `[start_date, end_date]` test; tối thiểu 60 train, 3 test). Tính `accuracy` (%), `precision`, `recall`, `confusion_matrix`.
- **Quant Walk-Forward Backtest (`ai/quant_backtest.py:run_walk_forward_backtest`):** Cửa sổ mở rộng (expanding window), các fold 7 phiên không chồng lấn (`step = 7`, `min_train_sessions = 120` hoặc `513` nếu có `TTM`). Mô phỏng chiến lược Long-only không đòn bẩy (`position = 1` khi `median > 0`), tính phí mua/bán `0.0015` và trượt giá `0.0005`. Trả về lợi suất gộp/ròng, vòng quay (`turnover`), bảng ablation (có/không phí, biến thể đặc trưng), và các chỉ số rủi ro (`VaR`, `CVaR`, `max_drawdown`, `Sharpe`, `Sortino`, `Calmar` với `periods_per_year = 36`).
- **Sentiment Direction (`ai/sentiment_direction.py`):** Walk-forward +7 phiên ngoài mẫu (OOS), đo `accuracy`, `balanced_accuracy`, `brier_score`.
- *(Không ghi nhận số liệu độ chính xác cố định trong tài liệu này vì độ chính xác phụ thuộc dữ liệu thị trường theo từng mã và thời điểm chạy thực tế).*

### 4.7. Những giới hạn hiện tại của phần AI (bằng chứng từ code)
1. **Thiếu model lưu sẵn cho đa số mã (`ai/saved_models/`):** Chỉ có 5 mã có file lưu sẵn và không đồng đều (`ACB`, `BID`, `VCB` đủ 3 file; `FPT` thiếu `_transformer.keras`; `VHM` thiếu `_lgbm.pkl` và `_xgb.pkl`).
2. **Weights/Repos tùy chọn chưa đóng gói sẵn trong workspace:** Thư mục `models/sentiment/phobert_finance/` hiện chỉ có file cấu hình/tokenizer (`config.json`, `vocab.txt`, `bpe.codes`), chưa có file trọng số nhị phân (`model.safetensors`/`pytorch_model.bin`); `Chronos-2`, `TTM R2.1`, `TimeXer`, `iTransformer` phụ thuộc đường dẫn ngoài hoặc tải qua `scripts/download_*.py`.
3. **Fallback âm thầm ở nhánh Classic & NLP:** Nếu thiếu `xgboost` hoặc `tensorflow`, `ai/predictor.py` âm thầm thay bằng `predict_lgbm`; nếu thiếu weights `PhoBERT`, `utils/sentiment_fetcher.py` hạ về từ điển từ khóa.
4. **Hạn chế của `ai/backtest.py`:** Hàm `_build_model()` đang map cả `"Transformer"` và `"Hybrid"` về `LGBMClassifier`, nên backtest Classic không đánh giá đúng kiến trúc Transformer/Hybrid v2 thực tế.
5. **Dự báo 7 ngày nhánh Classic mang tính heuristic:** Mô hình Classic chỉ huấn luyện nhãn 1 ngày (`next_close > close`), vùng giá 7 ngày chỉ nhân tuyến tính theo ATR.
6. **Ràng buộc độ dài dữ liệu:** `TTM` đòi hỏi `>= 513` phiên; chế độ Pro đòi hỏi `>= 344` phiên và dữ liệu tin tức Việt/Anh lịch sử đủ ngưỡng (`>= 20` phiên VI, `>= 8` phiên EN).
7. **Tồn tại song song 2 pipeline dữ liệu & 1 file legacy:** `models/stock.py` (SQL Server) và `utils/data_fetcher.py` (CSV) chạy độc lập; `ai/data_fetcher.py` là code cũ không còn nơi nào import.

---

## 5. Cơ sở dữ liệu (SQL Server)

Nguồn: `Database/schema.sql`, `Database/ai_hybrid_features.sql`, `Database/test_control_schema.sql`.

### 5.1. Danh sách bảng, khóa và chức năng sử dụng

| Tên bảng | Khóa chính (PK) | Các cột chính | Khóa ngoại (FK) & Ràng buộc nổi bật | Chức năng / Module sử dụng |
| :--- | :--- | :--- | :--- | :--- |
| **`users`** | `id` (INT IDENTITY) | `username` (UNIQUE), `email` (UNIQUE), `password_hash`, `full_name`, `phone`, `role` (`'user'`/`'admin'`), `cash_balance`, `paper_balance`, `is_active`, `created_at`, `updated_at` | `cash_balance >= 0`, `paper_balance >= 0` | Đăng nhập/đăng ký (`auth.py`), quản trị (`admin.py`), giao dịch (`trading.py`, `paper_trading.py`), tổng tài sản (`dashboard.py`) |
| **`stocks`** | `id` (INT IDENTITY) | `symbol` (UNIQUE), `company_name`, `exchange`, `sector`, `current_price`, `open_price`, `high_price`, `low_price`, `price_change`, `volume`, `market_cap`, `pe_ratio`, `description`, `last_updated` | `symbol` là khóa tham chiếu của `transactions`, `portfolio` | Danh sách/chi tiết cổ phiếu (`stocks.py`), cập nhật giá (`app.py`), giao dịch, biểu đồ, AI |
| **`transactions`** | `id` (INT IDENTITY) | `user_id`, `stock_symbol`, `transaction_type` (`'BUY'`/`'SELL'`), `quantity`, `price`, `total_amount`, `fee`, `net_amount`, `status` (`'PENDING'`/`'COMPLETED'`/`'CANCELLED'`), `is_paper` (BIT), `created_at` | FK `user_id -> users(id)`, `stock_symbol -> stocks(symbol)`; CHECK `total_amount = ROUND(price * quantity, 2)` và khớp `net_amount` theo chiều | Giao dịch thật (`is_paper=0`, `trading.py`), Paper Trading (`is_paper=1`, `paper_trading.py`), lịch sử, thống kê Admin |
| **`portfolio`** | `id` (INT IDENTITY) | `user_id`, `stock_symbol`, `quantity`, `avg_cost`, `total_invested`, `is_paper` (BIT), `created_at`, `updated_at` | FK `user_id -> users(id) ON DELETE CASCADE`, `stock_symbol -> stocks(symbol)`; UNIQUE `(user_id, stock_symbol, is_paper)` | Danh mục nắm giữ (`portfolio.py`, `paper_trade.py`), tính lãi/lỗ, rủi ro, tối ưu danh mục |
| **`trade_idempotency`** | `id` (INT IDENTITY) | `user_id`, `idempotency_key`, `request_hash` (CHAR 64), `operation_type` (`'BUY'`/`'SELL'`), `status` (`'PROCESSING'`/`'COMPLETED'`/`'FAILED'`), `response_payload`, `transaction_id`, `created_at`, `updated_at`, `completed_at` | FK `user_id -> users(id)`, `transaction_id -> transactions(id)`; UNIQUE `(user_id, idempotency_key)` | Chống gửi trùng lệnh mua/bán (`trading.py`, `paper_trading.py`) |
| **`price_history`** | `id` (INT IDENTITY) | `stock_symbol`, `trade_date` (DATE), `open_price`, `high_price`, `low_price`, `close_price`, `volume` | UNIQUE `(stock_symbol, trade_date)` (không có FK sang `stocks`) | Cache nến OHLCV cho biểu đồ (`charts.py`, `api.py`), rủi ro, tối ưu hóa, AI (`models/stock.py`) |
| **`watchlist`** | `id` (INT IDENTITY) | `user_id`, `stock_symbol`, `note`, `added_at` | FK `user_id -> users(id) ON DELETE CASCADE`; UNIQUE `(user_id, stock_symbol)` | Theo dõi cổ phiếu (`watchlist.py`, `alerts.py`, `dashboard.py`, `stocks.py`) |
| **`alerts`** | `id` (INT IDENTITY) | `user_id`, `stock_symbol`, `alert_type` (`'PRICE_ABOVE'`/`'PRICE_BELOW'`), `threshold`, `message`, `is_triggered`, `is_active`, `triggered_at`, `created_at` | FK `user_id -> users(id) ON DELETE CASCADE` | Cảnh báo giá (`alerts.py`, `models/alert.py`) |
| **`ai_predictions`** | `id` (INT IDENTITY) | `stock_symbol`, `model_type`, `predict_date`, `predicted_price`, `actual_price`, `accuracy`, `prediction_signal`, `sentiment_score`, `prob_up`, `confidence`, `created_at` | UNIQUE `(stock_symbol, model_type, predict_date)`; CHECK `model_type`, `prediction_signal`, `accuracy` (0..100) | Lưu kết quả dự báo Classic & lịch sử AI (`ai.py`, `dashboard.py`, `models/stock.py`) |
| **`ai_pro_payments`** | `id` (BIGINT IDENTITY) | `user_id`, `amount`, `starts_at`, `expires_at` | FK `user_id -> dbo.users(id)`; CHECK `amount > 0`, `expires_at > starts_at` | Quản lý gói AI Pro 30 ngày (`ai_forecast.py`, trừ tiền trong `paper_trading.py`) |
| **`ai_hybrid_forecasts`** | `id` (BIGINT IDENTITY) | `user_id`, `symbol`, `plan` (`'basic'`/`'pro'`), `data_as_of` (DATE), `result_json`, `saved_at` | FK `user_id -> dbo.users(id)`; UNIQUE `(user_id, symbol, plan, data_as_of)` | Lưu kết quả dự báo 7 phiên JSON của Basic/Pro (`ai_forecast.py`) |
| **`market_news`** | `id` (INT IDENTITY) | `news_type`, `stock_symbol`, `title`, `summary`, `source`, `url`, `published_at`, `price`, `price_change`, `sentiment_score`, `sentiment_label`, `created_at` | Index theo `news_type`, `published_at` | Trang tin tức (`news.py`) và nguồn tin cho `sentiment_fetcher.py` |
| **`stock_news`** | `id` (INT IDENTITY) | `stock_symbol`, `title`, `summary`, `link`, `source`, `category`, `published_at`, `sentiment_score`, `sentiment_label`, `created_at` | UNIQUE `(link)` (`UX_stock_news_link`) | Nguồn tin theo mã cho pipeline cảm xúc AI (`sentiment_fetcher.py`, `models/stock.py`) |
| **`market_sentiment`** | `id` (INT IDENTITY) | `sentiment_date` (UNIQUE), `total_buy`, `total_sell`, `buy_sell_ratio`, `gainers`, `losers`, `unchanged`, `market_score`, `sentiment_label`, `top_bought_symbol`, `created_at` | UNIQUE `(sentiment_date)` | **Chưa sử dụng** trong mã nguồn Python hiện tại |

*(Ngoài ra, `Database/test_control_schema.sql` định nghĩa thêm 2 bảng `dbo.test_provisioning_state` và `dbo.test_db_provenance` cùng 2 stored procedures `usp_test_provisioning_bootstrap`, `usp_test_provisioning_revoke` để kiểm soát tính toàn vẹn môi trường Test DB).*

### 5.2. Quan hệ giữa các bảng
- `users` là bảng trung tâm: liên kết `1-N` tới `transactions`, `portfolio`, `trade_idempotency`, `watchlist`, `alerts`, `ai_pro_payments`, `ai_hybrid_forecasts`.
- `stocks` liên kết `1-N` (qua `symbol`) tới `transactions` và `portfolio`. Các bảng `price_history`, `watchlist`, `alerts`, `ai_predictions`, `ai_hybrid_forecasts`, `market_news`, `stock_news` tham chiếu `stock_symbol` ở mức logic (không ràng buộc FK cứng để linh hoạt khi cache lịch sử/tin tức).
- `trade_idempotency` liên kết `N-1` tới `transactions(id)` để truy vết giao dịch đã khớp khi replay request trùng.

---

## 6. Luồng nghiệp vụ chi tiết

### 6.1. Mua cổ phiếu (`routers/trade.py:buy` -> `services/trading.py:TradingService.buy`)
1. Chuẩn hóa `symbol`, `quantity` (nguyên dương `>= 1`), kiểm tra `idempotency_key` và hash request (`build_request_hash`).
2. Mở transaction SQL Server (`autocommit=False`, `SET XACT_ABORT ON`, `SET LOCK_TIMEOUT 10000`).
3. Khóa dòng user: `SELECT id, cash_balance FROM users WITH (UPDLOCK, HOLDLOCK) WHERE id = ? AND is_active = 1`.
4. Kiểm tra tồn tại cổ phiếu & lấy `current_price` từ bảng `stocks`.
5. Tính tiền (`calculate_trade_amounts`): `total_amount = ROUND(price * quantity, 2)`, `fee = ROUND(total_amount * 0.0015, 0)`, `net_amount = total_amount + fee`. Kiểm tra `cash_balance >= net_amount`.
6. Trừ tiền nguyên tử trên `users`, chèn bản ghi `'COMPLETED'` (`is_paper = 0`) vào `transactions`.
7. Khóa và cập nhật `portfolio` (`WITH (UPDLOCK, HOLDLOCK)`, `is_paper = 0`) theo giá vốn bình quân gia quyền.
8. Lưu trạng thái `COMPLETED` vào `trade_idempotency` và `commit()` (tự động retry tối đa 2 lần nếu gặp deadlock `1205`).

### 6.2. Bán cổ phiếu (`routers/trade.py:sell` -> `services/trading.py:TradingService.sell`)
1. Tương tự bước 1–4 của luồng mua, nhưng khóa thêm dòng `portfolio` (`is_paper = 0`) để kiểm tra `portfolio.quantity >= quantity`.
2. Tính tiền: `fee = ROUND(total_amount * 0.0015, 0)`, `net_amount = total_amount - fee`.
3. Cộng `net_amount` vào `users.cash_balance`, chèn bản ghi `SELL` vào `transactions`.
4. Giảm `quantity` trong `portfolio` (giữ nguyên `avg_cost`, cập nhật `total_invested = new_qty * avg_cost`); nếu `new_qty == 0` thì xóa dòng khỏi `portfolio`.
5. Cập nhật `trade_idempotency` và `commit()`.

### 6.3. Cập nhật danh mục (`_apply_buy_portfolio`, `_apply_sell_portfolio`, `models/portfolio.py`)
- **Khi mua mới:** `avg_cost = price`, `total_invested = price * quantity`.
- **Khi mua thêm (đã nắm giữ):** Giá vốn bình quân gia quyền:
  $$\text{avg\_cost}_{\text{mới}} = \text{ROUND}\left(\frac{\text{qty}_{\text{cũ}} \times \text{avg\_cost}_{\text{cũ}} + \text{qty}_{\text{mua}} \times \text{price}}{\text{qty}_{\text{cũ}} + \text{qty}_{\text{mua}}}, 2\right)$$
  và `total_invested = new_qty * avg_cost_mới`.
- **Khi bán:** `avg_cost` không đổi; bán hết thì xóa bản ghi.

### 6.4. Tính lãi/lỗ (`models/portfolio.py:get_holdings`, `routers/portfolio.py:index`, `routers/dashboard.py`)
- **Lãi/lỗ chưa thực hiện (Unrealized PnL):** `market_value = current_price * quantity`; `unrealized_pnl = (current_price - avg_cost) * quantity`; `pnl_pct = (current_price - avg_cost) / avg_cost * 100`.
- **Lãi/lỗ trong phiên (`routers/dashboard.py:_compute_day_pnl`):** Từ `price_change` (%) suy ra giá tham chiếu phiên trước `prev_close = current_price / (1 + price_change / 100)`, cộng dồn `(current_price - prev_close) * quantity`.
- **Tổng tài sản (`models/user.py:get_user_assets`):** `cash_balance + SUM(portfolio.quantity * stocks.current_price)`.

### 6.5. Tính rủi ro (`services/portfolio_risk.py`)
1. `calculate_holdings_risk_snapshot()`: Lấy tỷ trọng từng mã theo giá trị thị trường hiện tại (`mv / total_mv`), lấy tối đa `253` phiên giá đóng cửa gần nhất từ `price_history`, tính lợi suất ngày (`pct_change()`) và ghép chuỗi lợi suất danh mục (inner join theo ngày, fallback outer join điền `0.0` nếu không trùng ngày).
2. `calculate_risk_metrics(confidence=0.95, risk_free_rate=0.0, periods_per_year=252)`:
   - **VaR:** Phân vị `(1 - confidence)` của chuỗi lợi suất (đảo dấu dương).
   - **CVaR:** Trung bình phần đuôi các phiên có lợi suất `<= -VaR`.
   - **Max Drawdown:** Độ sụt giảm tối đa từ đỉnh của đường cong tích lũy `cumprod(1 + r)`.
   - **Sharpe:** `mean(excess) / std(excess, ddof=1) * sqrt(252)`.
   - **Sortino:** `mean(excess) / sqrt(mean(min(excess, 0)^2)) * sqrt(252)`.
   - **Calmar:** `(mean(r) * 252) / max_drawdown`.

### 6.6. Tối ưu tỷ trọng (`services/portfolio_optimization.py:optimize_portfolio`)
1. Yêu cầu tối thiểu 2 mã đang nắm giữ và `>= 30` phiên lợi suất đồng bộ theo ngày (`MIN_OBSERVATIONS = 30`).
2. Ràng buộc: `0 <= w_i <= 0.50` (`DEFAULT_MAX_WEIGHT`), `sum(w) = 1.0`.
3. **Mean-Variance (`optimize_mean_variance`):** Ước lượng lợi suất kỳ vọng năm hóa (`mean * 252`) và ma trận hiệp phương sai co rút Ledoit-Wolf (`LedoitWolf().fit(obs).covariance_ * 252`); cực tiểu hóa `risk_aversion * (w^T Σ w) - μ^T w` (mặc định `risk_aversion = 3.0`) bằng thuật toán `SLSQP`.
4. **CVaR (`optimize_cvar`):** Giải bài toán quy hoạch tuyến tính Rockafellar-Uryasev trên các kịch bản lịch sử bằng `linprog(..., method="highs")` để cực tiểu hóa `ζ + (1 / ((1 - α) * T)) * sum(s_t)`.

### 6.7. Dự báo AI (`routers/ai.py`, `services/ai_forecast.py`)
1. **Nhánh Classic (`/ai/api/predict`):** Lấy lịch sử giá từ DB (`_get_history_df`), tính 29 đặc trưng kỹ thuật (`ai/indicators.py`), chạy `run_prediction()` (`LightGBM` / `XGBoost` / `Transformer` / `Hybrid v2`), lưu kết quả vào `ai_predictions` và trả tín hiệu (`MUA` / `BÁN` / `GIỮ`) + vùng giá 7 ngày.
2. **Nhánh Quant/Hybrid (`/ai/api/hybrid/predict`):** Kiểm tra quyền (`basic` miễn phí; `pro` kiểm tra `ForecastService.has_active_pro()` và `pro_readiness()`). Kiểm tra cache DB `ai_hybrid_forecasts` (theo `user_id, symbol, plan, data_as_of`); nếu chưa có thì gọi `forecast_hybrid()` hoặc `forecast_pro()`, lưu JSON kết quả xuống `ai_hybrid_forecasts` và trả về P10/P50/P90 lợi suất 7 phiên.

### 6.8. Giao dịch mô phỏng — Paper Trading (`routers/paper_trade.py`, `services/paper_trading.py`)
1. **Tiền gốc & Tiền khả dụng (`PaperTradingService._read_cash`):** `users.paper_balance` lưu tiền gốc (mặc định 100 triệu + tiền nạp thêm). Tiền mặt khả dụng được tính động: `paper_balance + SUM(SELL net_amount - BUY net_amount với is_paper=1) - SUM(ai_pro_payments.amount)`.
2. **Nạp tiền (`deposit`):** Nạp từ 10 triệu đến 500 triệu/lần (tổng tối đa 2 tỷ), cộng trực tiếp vào `users.paper_balance`.
3. **Mua/Bán ảo (`buy`, `sell`):** Quy trình khóa dòng, tính phí `0.15%`, cập nhật `portfolio` (`is_paper = 1`) và `trade_idempotency` tương tự giao dịch thật.
4. **Reset (`reset`):** Xóa `trade_idempotency` liên quan paper, xóa `transactions` và `portfolio` có `is_paper = 1`, đặt lại `users.paper_balance = 100,000,000`.

---

## 7. Xác định bản chất mục "Giao dịch thật"

**Kết luận: Mục "Giao dịch thật" (`/trade`, `/buy`, `/sell`) KHÔNG kết nối tới bất kỳ công ty chứng khoán (CTCK) hay sở giao dịch nào; toàn bộ là giao dịch mô phỏng nội bộ trên cơ sở dữ liệu SQL Server.**

**Bằng chứng cụ thể trong mã nguồn:**
1. **`services/trading.py` (`TradingService._execute_trade`):** Toàn bộ quá trình khớp lệnh chỉ thực hiện truy vấn SQL Server nội bộ qua `pyodbc` (`get_runtime_connection_factory()`): đọc giá hiện tại từ bảng cục bộ `stocks` (`SELECT symbol, current_price FROM stocks WHERE symbol = ?`), trừ/cộng cột `users.cash_balance`, ghi trạng thái `'COMPLETED'` vào bảng `transactions` (`is_paper = 0`), và cập nhật bảng `portfolio` (`is_paper = 0`). Không có bất kỳ lời gọi HTTP hay SDK đặt lệnh nào ra ngoài trong `routers/trade.py` và `services/trading.py`.
2. **`config.py` (`get_vnstock_source`) & `models/stock.py`:** Các tên CTCK xuất hiện trong dự án (`ssi`, `dnse`, `tcbs`, `fhsc`, `vndirect`) chỉ được dùng cho **luồng đọc dữ liệu giá lịch sử/realtime (OHLCV market data)** qua `vnstock` OpenAPI hoặc `finfo-api.vndirect.com.vn`, hoàn toàn không có kết nối tài khoản giao dịch chứng khoán hay API đặt lệnh thật.
3. **Điểm khác biệt duy nhất giữa "Giao dịch thật" và "Paper Trading" trong hệ thống:** Nằm ở nguồn số dư (`users.cash_balance` so với `users.paper_balance` + dòng tiền ảo), cờ phân biệt `is_paper = 0` hay `1` trong hai bảng `transactions` và `portfolio`, và việc Paper Trading cho phép nạp thêm tiền ảo hoặc reset tài khoản về mốc ban đầu.
