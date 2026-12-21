# M.A. Berne Construction — Zero-Cost Local Invoicer

## Setup Steps (WSL2 Ubuntu)
1. Unzip this folder into your WSL2 home directory:
   ```bash
   mkdir -p ~/maberne-invoicer
   unzip maberne-invoicer-starter.zip -d ~
   cd ~/maberne-invoicer
   ```
2. Verify `.env` has your LM Studio endpoint (`http://YOUR_TAILSCALE_IP:1234/v1`) and Mike's number (`15550100199`).
3. Start the container:
   ```bash
   docker compose up -d --build
   ```
4. Check health:
   ```bash
   curl http://localhost:8000/health
   ```
5. Send a test draft invoice:
   ```bash
   curl -X POST http://localhost:8000/webhook/message \
     -H "Content-Type: application/json" \
     -d '{"sender": "15550100199", "text": "Billed CS Lester 14 hours on 722 Hurstborne, plus $42.50 in saw blades and $11 parking."}'
   ```
6. Test an edit:
   ```bash
   curl -X POST http://localhost:8000/webhook/message \
     -H "Content-Type: application/json" \
     -d '{"sender": "15550100199", "text": "EDIT change labor to 16 hours"}'
   ```
7. Approve the draft:
   ```bash
   curl -X POST http://localhost:8000/webhook/message \
     -H "Content-Type: application/json" \
     -d '{"sender": "15550100199", "text": "YES"}'
   ```
Generated PDFs are saved to `~/maberne-invoicer/data/pdfs/`.
