#!/usr/bin/env bash
# goreleaser post hook for every build target; acts only on .exe (flockd,
# tera for windows/amd64) and is a no-op for the rest. Authenticode via
# Azure Trusted Signing (default) or an OV certificate in Azure Key Vault
# (AZURE_SIGNING_BACKEND=keyvault) using jsign, so the whole release stays
# on one Linux runner (the azure/trusted-signing-action is Windows-only).
# Policy: scripts/release/lib.sh. teraflock/flockd#26, docs#37.
#
# Needs secrets AZURE_TENANT_ID, AZURE_CLIENT_ID, AZURE_CLIENT_SECRET (a
# service principal) and, per backend:
#   trustedsigning  AZURE_SIGNING_ENDPOINT (e.g. eus.codesigning.azure.net),
#                   AZURE_SIGNING_ACCOUNT, AZURE_SIGNING_PROFILE; role
#                   "Artifact Signing Certificate Profile Signer"
#   keyvault        AZURE_KEYVAULT_NAME (short name or https URL),
#                   AZURE_KEYVAULT_CERT, optional AZURE_KEYVAULT_TSA_URL;
#                   roles "Key Vault Crypto User" and "Key Vault
#                   Certificate User" on the vault
# The client secret goes to
# the token endpoint through a temp file, the access token reaches jsign
# through the environment: neither is ever on a command line.
set -euo pipefail
# shellcheck source=lib.sh
. "$(dirname "$0")/lib.sh"

file=${1:?usage: sign-windows.sh <file>}
case "$file" in
*.exe | *.dll | *.msi) ;;
*) exit 0 ;;
esac
name=$(basename "$file")

if ! have_azure_secrets; then
  skip_or_fail windows "$AZURE_LABEL settings missing: $(missing "${AZURE_SECRETS[@]}" "${AZURE_VARS[@]}")"
fi
require_tool java "a JRE (ubuntu-latest runners have one)"
require_tool curl "curl"
require_tool jq "jq"
jar=${JSIGN_JAR:-}
if [ ! -f "$jar" ]; then
  log "ERROR: JSIGN_JAR is not set or missing (run scripts/release/install-tools.sh)"
  exit 1
fi

case "${AZURE_SIGNING_BACKEND:-trustedsigning}" in
keyvault)
  scope=https://vault.azure.net/.default
  # jsign takes the leaf from the vault and fetches the intermediate from
  # the certificate's AIA URL. Any RFC 3161 timestamp server works.
  jsign_args=(
    --storetype AZUREKEYVAULT
    --keystore "$AZURE_KEYVAULT_NAME"
    --alias "$AZURE_KEYVAULT_CERT"
    --tsaurl "${AZURE_KEYVAULT_TSA_URL:-http://timestamp.digicert.com}"
  )
  ;;
*)
  scope=https://codesigning.azure.net/.default
  jsign_args=(
    --storetype TRUSTEDSIGNING
    --keystore "${AZURE_SIGNING_ENDPOINT#https://}"
    --alias "$AZURE_SIGNING_ACCOUNT/$AZURE_SIGNING_PROFILE"
    --tsaurl http://timestamp.acs.microsoft.com
  )
  ;;
esac

umask 077
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
printf '%s' "$AZURE_CLIENT_SECRET" >"$tmp/secret"
# OAuth2 client-credentials token scoped to the chosen signing service.
AZURE_SIGNING_TOKEN=$(curl -fsS --retry 3 -X POST \
  --data-urlencode grant_type=client_credentials \
  --data-urlencode "client_id=$AZURE_CLIENT_ID" \
  --data-urlencode "scope=$scope" \
  --data-urlencode "client_secret@$tmp/secret" \
  "${AZURE_AUTHORITY_HOST:-https://login.microsoftonline.com}/$AZURE_TENANT_ID/oauth2/v2.0/token" |
  jq -r '.access_token // empty')
if [ -z "$AZURE_SIGNING_TOKEN" ]; then
  log "ERROR: windows: could not obtain an Azure access token for the signing service"
  exit 1
fi
export AZURE_SIGNING_TOKEN

log "windows: signing $name (Authenticode, $AZURE_LABEL, RFC 3161 timestamp)"
java -jar "$jar" "${jsign_args[@]}" \
  --storepass env:AZURE_SIGNING_TOKEN \
  --alg SHA-256 --tsmode RFC3161 \
  "$file"
log "windows: $name signed"
