// Copyright 2026-2027 肖其顿 (XIAO QI DUN)
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package jxrgo

import (
	"context"
	"errors"
	"strings"
)

// FormatError 表示码流、容器或参数格式错误
// Op说明触发错误的操作名，Detail描述具体格式原因
type FormatError struct {
	Op     string
	Detail string
	err    error
}

// UnsupportedError 表示尚不支持的格式特性或处理能力
// Op说明触发错误的操作名，Detail描述具体不支持的特性
type UnsupportedError struct {
	Op     string
	Detail string
	err    error
}

// jxrCallbackError 标记来自外部回调的原始错误以便在公开入口原样透传
type jxrCallbackError struct {
	err error
}

// wrapJXRError 将公开入口返回的哨兵错误统一包装为指针结构化错误，并保留取消、关闭与I/O语义
// 入参: op 公开操作名, err 待归一化错误
// 返回: error 归一化后的错误
func wrapJXRError(op string, err error) error {
	if err == nil {
		return nil
	}
	var cbErr jxrCallbackError
	if errors.As(err, &cbErr) {
		return cbErr.err
	}
	var formatErr *FormatError
	if errors.As(err, &formatErr) {
		return err
	}
	var unsupportedErr *UnsupportedError
	if errors.As(err, &unsupportedErr) {
		return err
	}
	if errors.Is(err, ErrClosed) || errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return err
	}
	if errors.Is(err, ErrUnsupported) {
		return &UnsupportedError{Op: op, Detail: jxrErrorDetail(err, ErrUnsupported), err: err}
	}
	if errors.Is(err, ErrInvalid) {
		return &FormatError{Op: op, Detail: jxrErrorDetail(err, ErrInvalid), err: err}
	}
	return err
}

// jxrErrorDetail 从已包装哨兵的错误文本中剥离重复的哨兵前缀
// 入参: err 原始错误, sentinel 匹配的哨兵错误
// 返回: string 精简后的原因描述
func jxrErrorDetail(err, sentinel error) string {
	msg := err.Error()
	prefix := sentinel.Error()
	if msg == prefix {
		return ""
	}
	return strings.TrimPrefix(msg, prefix+": ")
}

// Error 返回外部回调原始错误的描述
// 返回: string 原始错误描述
func (e jxrCallbackError) Error() string {
	return e.err.Error()
}

// Unwrap 返回外部回调的原始错误
// 返回: error 原始错误
func (e jxrCallbackError) Unwrap() error {
	return e.err
}

// Error 返回格式错误描述
// 返回: string 错误描述
func (e *FormatError) Error() string {
	if e == nil {
		return ErrInvalid.Error()
	}
	if e.Op != "" && e.Detail != "" {
		return e.Op + ": invalid format: " + e.Detail
	}
	if e.Op != "" {
		return e.Op + ": invalid format"
	}
	if e.Detail != "" {
		return "invalid format: " + e.Detail
	}
	return ErrInvalid.Error()
}

// Unwrap 返回底层原因错误或通用无效数据错误以便通过errors.Is匹配
// 返回: error 底层错误或ErrInvalid
func (e *FormatError) Unwrap() error {
	if e == nil {
		return nil
	}
	if e.err != nil {
		return e.err
	}
	return ErrInvalid
}

// Error 返回不支持特性的错误描述
// 返回: string 错误描述
func (e *UnsupportedError) Error() string {
	if e == nil {
		return ErrUnsupported.Error()
	}
	if e.Op != "" && e.Detail != "" {
		return e.Op + ": unsupported: " + e.Detail
	}
	if e.Op != "" {
		return e.Op + ": unsupported"
	}
	if e.Detail != "" {
		return "unsupported: " + e.Detail
	}
	return ErrUnsupported.Error()
}

// Unwrap 返回底层原因错误或通用不支持错误以便通过errors.Is匹配
// 返回: error 底层错误或ErrUnsupported
func (e *UnsupportedError) Unwrap() error {
	if e == nil {
		return nil
	}
	if e.err != nil {
		return e.err
	}
	return ErrUnsupported
}
