import { useState, useEffect, useRef, useId } from 'react';
import { fetchModels } from '../api/chatApi.js';

// Mọi model server trả về đều được chọn: Gemini 3.1 Flash-Lite hiện lại để người dùng tự
// chuyển khi quota Gemini 3.5 hết; Qwen (Ollama) chỉ được server trả cho admin.
// Tùy chọn bật/tắt fallback cũ đã bỏ: server luôn tự chuyển model dự phòng khi model chính lỗi.
const LEGACY_FALLBACK_KEY = 'acneAdvisorAllowModelFallback';
// Khớp chiều rộng .model-picker-list trong styles.css.
const LIST_WIDTH = 256;
const VIEWPORT_GUTTER = 16;

function modelId(model) {
  return model.model_id || model.model;
}

function modelKey(model) {
  return `${model.provider}|${modelId(model)}`;
}

function fullModelLabel(model) {
  const label = model.display_name || model.label || modelId(model);
  return label.replace(/\s+Local$/i, '').trim();
}

function compactModelLabel(model) {
  const label = fullModelLabel(model);
  const normalized = `${label} ${modelId(model)}`.toLowerCase();
  if (normalized.includes('gemini') && normalized.includes('3.5') && normalized.includes('lite')) {
    return 'Gemini 3.5 Flash-Lite';
  }
  if (normalized.includes('gemini') && normalized.includes('3.1') && normalized.includes('lite')) {
    return 'Gemini 3.1 Flash-Lite';
  }
  if (normalized.includes('gemini') && normalized.includes('3.5')) return 'Gemini 3.5';
  if (normalized.includes('gemini') && normalized.includes('2.5')) return 'Gemini 2.5';
  if (normalized.includes('qwen') && normalized.includes('3:8b')) return 'Qwen 3:8B';
  if (normalized.includes('qwen')) return 'Qwen';
  return label.replace(/\s+Flash(?:-Lite)?/i, '').replace(/\s+/g, ' ').trim();
}

function selectableModels(catalog) {
  return catalog.filter((m) => m.available);
}

function ModelIcon({ model }) {
  const local = model?.type === 'local' || model?.provider === 'ollama';
  return (
    <svg className="model-picker-icon" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor"
      strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {local ? (
        <>
          <rect x="4" y="5" width="16" height="11" rx="2" />
          <path d="M2.5 19h19" />
        </>
      ) : (
        <path d="M7.5 18.5h9.25a4.25 4.25 0 0 0 .6-8.46A6 6 0 0 0 5.9 11.6 3.5 3.5 0 0 0 7.5 18.5Z" />
      )}
    </svg>
  );
}

export default function ModelSelector({ onModelConfigChange, backendOnline = true }) {
  const [models, setModels] = useState([]);
  const [open, setOpen] = useState(false);
  const [activeIndex, setActiveIndex] = useState(0);
  const [alignEnd, setAlignEnd] = useState(false);
  const containerRef = useRef(null);
  const triggerRef = useRef(null);
  const optionRefs = useRef([]);
  const listboxId = useId();
  const [selectedProvider, setSelectedProvider] = useState(
    () => localStorage.getItem('acneAdvisorSelectedProvider') || 'gemini'
  );
  const [selectedModel, setSelectedModel] = useState(
    () => localStorage.getItem('acneAdvisorSelectedModel') || ''
  );
  const [loading, setLoading] = useState(true);
  const [retryTick, setRetryTick] = useState(0);

  useEffect(() => {
    localStorage.removeItem(LEGACY_FALLBACK_KEY);
  }, []);

  // Tải danh sách model (tự tải lại khi backend vừa online hoặc sau lỗi mạng tạm thời)
  useEffect(() => {
    if (models.length > 0) return undefined;
    let isMounted = true;
    let retryTimer = null;
    fetchModels()
      .then((data) => {
        if (!isMounted) return;
        const catalog = selectableModels(Array.isArray(data.models) ? data.models : []);
        setModels(catalog);
        const storedKey = `${localStorage.getItem('acneAdvisorSelectedProvider') || 'gemini'}|${
          localStorage.getItem('acneAdvisorSelectedModel') || ''
        }`;
        if (!catalog.some((m) => modelKey(m) === storedKey)) {
          const defaultModel = catalog.find(
            (m) => m.provider === data.default_provider && modelId(m) === (data.default_model_id || data.default_model)
          ) || catalog.find((m) => m.is_default) || catalog[0];
          if (defaultModel) {
            setSelectedProvider(defaultModel.provider);
            setSelectedModel(modelId(defaultModel));
          }
        }
        setLoading(false);
      })
      .catch((err) => {
        console.error('Failed to fetch models:', err);
        if (!isMounted) return;
        setLoading(false);
        if (backendOnline && retryTick < 3) {
          retryTimer = setTimeout(() => {
            if (isMounted) setRetryTick((n) => n + 1);
          }, 4000);
        }
      });
    return () => {
      isMounted = false;
      if (retryTimer) clearTimeout(retryTimer);
    };
  }, [backendOnline, models.length, retryTick]);

  // Đồng bộ lựa chọn lên composer và localStorage
  useEffect(() => {
    localStorage.setItem('acneAdvisorSelectedProvider', selectedProvider);
    if (selectedModel || !loading) {
      localStorage.setItem('acneAdvisorSelectedModel', selectedModel);
    }
    if (onModelConfigChange) {
      onModelConfigChange({
        llmProvider: selectedProvider,
        llmModel: selectedModel,
        allowModelFallback: true,
      });
    }
  }, [selectedProvider, selectedModel, loading, onModelConfigChange]);

  // Đóng danh sách khi bấm ra ngoài
  useEffect(() => {
    if (!open) return undefined;
    const handlePointerDown = (event) => {
      if (containerRef.current && !containerRef.current.contains(event.target)) setOpen(false);
    };
    document.addEventListener('pointerdown', handlePointerDown);
    return () => document.removeEventListener('pointerdown', handlePointerDown);
  }, [open]);

  // Đưa focus tới mục đang được trỏ khi danh sách mở
  useEffect(() => {
    if (open) optionRefs.current[activeIndex]?.focus();
  }, [open, activeIndex]);

  const selectedIndex = models.findIndex((m) => modelKey(m) === `${selectedProvider}|${selectedModel}`);
  const selected = selectedIndex >= 0 ? models[selectedIndex] : null;
  const disabled = loading || models.length === 0;
  const triggerLabel = loading
    ? 'Đang tải model…'
    : selected
      ? compactModelLabel(selected)
      : 'Không có model';

  const openList = () => {
    if (disabled) return;
    setActiveIndex(selectedIndex >= 0 ? selectedIndex : 0);
    // Mở về phía trái khi bên phải không đủ chỗ cho danh sách (ô chọn nằm sát mép phải composer).
    const rect = triggerRef.current?.getBoundingClientRect();
    setAlignEnd(Boolean(rect) && rect.left + LIST_WIDTH > window.innerWidth - VIEWPORT_GUTTER);
    setOpen(true);
  };

  const closeList = (restoreFocus = true) => {
    setOpen(false);
    if (restoreFocus) triggerRef.current?.focus();
  };

  const choose = (model) => {
    setSelectedProvider(model.provider);
    setSelectedModel(modelId(model));
    closeList();
  };

  const handleTriggerKeyDown = (event) => {
    if (['ArrowDown', 'ArrowUp', 'Enter', ' '].includes(event.key)) {
      event.preventDefault();
      openList();
    }
  };

  const handleListKeyDown = (event) => {
    const last = models.length - 1;
    if (event.key === 'ArrowDown') {
      event.preventDefault();
      setActiveIndex((i) => (i >= last ? 0 : i + 1));
    } else if (event.key === 'ArrowUp') {
      event.preventDefault();
      setActiveIndex((i) => (i <= 0 ? last : i - 1));
    } else if (event.key === 'Home') {
      event.preventDefault();
      setActiveIndex(0);
    } else if (event.key === 'End') {
      event.preventDefault();
      setActiveIndex(last);
    } else if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      if (models[activeIndex]) choose(models[activeIndex]);
    } else if (event.key === 'Escape') {
      event.preventDefault();
      closeList();
    } else if (event.key === 'Tab') {
      closeList(false);
    }
  };

  return (
    <div className="model-picker" ref={containerRef}>
      <button
        ref={triggerRef}
        type="button"
        className={`model-picker-trigger ${open ? 'model-picker-trigger-open' : ''}`}
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-controls={open ? listboxId : undefined}
        aria-label={`Model trả lời: ${selected ? fullModelLabel(selected) : triggerLabel}`}
        title={selected ? fullModelLabel(selected) : undefined}
        disabled={disabled}
        onClick={() => (open ? closeList() : openList())}
        onKeyDown={handleTriggerKeyDown}
      >
        {selected && <ModelIcon model={selected} />}
        <span className="model-picker-trigger-label">{triggerLabel}</span>
        <svg className="model-picker-chevron" width="14" height="14" viewBox="0 0 24 24" fill="none"
          stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="m6 9 6 6 6-6" />
        </svg>
      </button>

      {open && (
        <ul
          id={listboxId}
          className={`model-picker-list ${alignEnd ? 'model-picker-list-end' : ''}`}
          role="listbox"
          aria-label="Chọn model trả lời"
          onKeyDown={handleListKeyDown}
        >
          {models.map((model, index) => {
            const isSelected = index === selectedIndex;
            return (
              <li
                key={modelKey(model)}
                ref={(node) => { optionRefs.current[index] = node; }}
                role="option"
                aria-selected={isSelected}
                tabIndex={index === activeIndex ? 0 : -1}
                className={`model-picker-option ${isSelected ? 'model-picker-option-selected' : ''}`}
                onClick={() => choose(model)}
                onMouseEnter={() => setActiveIndex(index)}
              >
                <span className="model-picker-option-icon"><ModelIcon model={model} /></span>
                <span className="model-picker-option-name" title={fullModelLabel(model)}>
                  {compactModelLabel(model)}
                </span>
                <svg className="model-picker-check" width="16" height="16" viewBox="0 0 24 24" fill="none"
                  stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                  <path d="M5 12.5 10 17.5 19 7" />
                </svg>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
