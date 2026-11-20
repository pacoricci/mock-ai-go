# syntax=docker/dockerfile:1

FROM --platform=$BUILDPLATFORM golang:1.26.10-alpine3.23@sha256:0525c952defebc693cdaf62cdf43afa32be5a7f377e99260642ea19c240c708e AS builder

ARG TARGETOS
ARG TARGETARCH

WORKDIR /src

COPY go.mod ./
COPY cmd/mock-ai-go ./cmd/mock-ai-go
COPY docs ./docs
COPY internal ./internal

RUN CGO_ENABLED=0 GOOS="$TARGETOS" GOARCH="$TARGETARCH" go build -trimpath -ldflags="-s -w" -o /out/mock-ai-go ./cmd/mock-ai-go

FROM alpine:3.23.7@sha256:ff7f0c727dd796aa36787bfcd9a64bf35a6ce72a73451b3359fde849b6703d63

LABEL org.opencontainers.image.licenses="MIT"

RUN addgroup -S mockai && adduser -S -G mockai -H -h /nonexistent mockai

COPY --from=builder --chown=mockai:mockai /out/mock-ai-go /usr/local/bin/mock-ai-go
COPY LICENSE /usr/share/licenses/mock-ai-go/LICENSE

USER mockai

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
  CMD address=${HTTP_ADDR:-:8080}; host=${address%:*}; port=${address##*:}; \
      case "$host" in ''|0.0.0.0) host=127.0.0.1 ;; '[::]') host='[::1]' ;; esac; \
      wget -q -O /dev/null "http://$host:$port/openapi.yaml" || exit 1

ENTRYPOINT ["/usr/local/bin/mock-ai-go"]
