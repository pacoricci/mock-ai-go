package openai

import (
	"context"
	"errors"
	"net/http"

	"github.com/pacoricci/mock-ai-go/internal/chat"
)

func (h *Handler) createResponse(w http.ResponseWriter, r *http.Request) {
	request, ok := decodeJSONRequest[responseRequest](w, r)
	if !ok {
		return
	}

	domainRequest, contextItems, toolConfig, requestError := toResponseDomainRequest(request)
	if requestError != nil {
		writeResponseRequestError(w, requestError)
		return
	}

	format, formatError := normalizeResponseFormat(request.Text)
	if formatError != nil {
		writeResponseRequestError(w, formatError)
		return
	}

	chatModel, found := h.resolveChatModel(w, request.Model)
	if !found {
		return
	}
	generation, requestError := bindTextGeneration(chatModel, format)
	if requestError != nil {
		writeResponseRequestError(w, requestError)
		return
	}

	previousState, requestError, err := h.loadResponseState(request.PreviousResponseID, request.Model)
	if err != nil {
		if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
			return
		}
		writeResponseModelError(w, err)
		return
	}
	if requestError != nil {
		writeResponseRequestError(w, requestError)
		return
	}
	if requestError := validateResponseFunctionOutputs(previousState, contextItems); requestError != nil {
		writeResponseRequestError(w, requestError)
		return
	}

	contexts, requestError, err := prepareResponseContexts(previousState, request.Instructions, contextItems, toolConfig)
	if requestError != nil {
		writeResponseRequestError(w, requestError)
		return
	}
	if err != nil {
		writeResponseModelError(w, err)
		return
	}
	domainRequest.ContextState = &contexts.planning

	maxToolCalls := 0
	if toolConfig.MaxToolCalls != nil {
		maxToolCalls = *toolConfig.MaxToolCalls
	}
	toolPlan, err := chatModel.PlanTools(r.Context(), chat.ToolRequest{
		Request:           domainRequest,
		Tools:             toolConfig.DomainTools,
		Choice:            toolConfig.Choice,
		ParallelToolCalls: toolConfig.ParallelToolCalls,
		MaxToolCalls:      maxToolCalls,
	})
	if err != nil {
		if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
			return
		}
		writeResponseModelError(w, err)
		return
	}
	if !toolPlan.UseText {
		toolPlan.Usage, err = responseToolUsage(toolPlan.Usage, contexts.generation)
		if err != nil {
			writeResponseModelError(w, err)
			return
		}
	} else {
		domainRequest.ContextState = &contexts.generation
	}
	if toolPlan.UseText {
		requestError, err = generation.prepare(r.Context(), domainRequest, format)
		if requestError != nil {
			writeResponseRequestError(w, requestError)
			return
		}
		if err != nil {
			if !errors.Is(err, context.Canceled) && !errors.Is(err, context.DeadlineExceeded) {
				writeResponseModelError(w, err)
			}
			return
		}
	}
	sequence := h.sequence.Add(1)
	responseID, err := h.newResponseID()
	if err != nil {
		writeResponseModelError(w, err)
		return
	}
	metadata := newResponseGenerationMetadata(h, request, toolConfig, responseID, format.format)
	if request.Stream {
		domainRequest.StreamNonce = sequence
		if !toolPlan.UseText {
			h.streamToolResponse(w, r, domainRequest, chatModel, toolPlan, metadata, contexts.carry)
			return
		}
		h.streamResponse(w, r, domainRequest, generation, metadata, contexts.carry)
		return
	}
	if !toolPlan.UseText {
		h.completeToolResponse(w, r.Context(), toolPlan, metadata, contexts.carry)
		return
	}

	h.completeResponse(w, r, domainRequest, generation, metadata, contexts.carry)
}

func (h *Handler) completeResponse(
	w http.ResponseWriter,
	r *http.Request,
	domainRequest chat.Request,
	chatModel textGeneration,
	metadata responseGenerationMetadata,
	carryContext chat.ContextState,
) {
	completion, err := chatModel.Complete(r.Context(), domainRequest)
	if err != nil {
		if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
			return
		}
		writeResponseModelError(w, err)
		return
	}

	completedAt := h.now()
	response := metadata.textResource(completion.Content, completion.Usage, completedAt.Unix(), chatModel.incomplete())
	finalContext, err := carryContext.AbsorbAssistantText(completion.Content)
	if err != nil {
		writeResponseModelError(w, err)
		return
	}
	h.writeFinishedResponse(w, r.Context(), response, finalContext)
}

func (h *Handler) completeToolResponse(
	w http.ResponseWriter,
	ctx context.Context,
	plan chat.ToolPlan,
	metadata responseGenerationMetadata,
	carryContext chat.ContextState,
) {
	finalContext, err := carryContext.AbsorbToolCalls(plan.Calls)
	if err != nil {
		writeResponseModelError(w, err)
		return
	}
	completedAt := h.now()
	response := metadata.completedToolResource(plan.Calls, plan.Usage, completedAt.Unix())
	h.writeFinishedResponse(w, ctx, response, finalContext)
}

func (h *Handler) writeFinishedResponse(
	w http.ResponseWriter,
	ctx context.Context,
	response responseResource,
	finalContext chat.ContextState,
) {
	if ctx.Err() != nil {
		return
	}
	if err := h.storeFinishedResponse(response, finalContext); err != nil {
		if ctx.Err() == nil {
			writeResponseStoreError(w, err)
		}
		return
	}
	if ctx.Err() != nil || writeJSON(w, response) != nil {
		if response.Store {
			_ = h.responseStore.Delete(response.ID)
		}
	}
}
