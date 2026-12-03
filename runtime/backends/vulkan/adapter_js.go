//go:build js && wasm

package vulkan

import (
	"fmt"
	"syscall/js"
)

// The browser build has no Vulkan loader. Its compute adapter is exposed by
// navigator.gpu, and may be absent even when the browser implements WebGPU.
func init() {
	probeBrowserAdapter = func() (name string, available bool, err error) {
		defer func() {
			if e := recover(); e != nil {
				name, available, err = "", false, fmt.Errorf("WebGPU adapter probe: %v", e)
			}
		}()
		navigator := js.Global().Get("navigator")
		if !navigator.Truthy() {
			return "", false, nil
		}
		gpu := navigator.Get("gpu")
		if !gpu.Truthy() {
			return "", false, nil
		}
		adapter, err := awaitBrowserGPU(gpu.Call("requestAdapter"))
		if err != nil || !adapter.Truthy() {
			return "", false, err
		}
		device, err := awaitBrowserGPU(adapter.Call("requestDevice"))
		if err != nil || !device.Truthy() {
			return "", false, err
		}
		defer device.Call("destroy")
		if info := adapter.Get("info"); info.Truthy() {
			if description := info.Get("description"); description.Type() == js.TypeString {
				name = description.String()
			}
		}
		return name, true, nil
	}
}

func awaitBrowserGPU(promise js.Value) (js.Value, error) {
	type result struct {
		value js.Value
		err   error
	}
	done := make(chan result, 1)
	success := js.FuncOf(func(_ js.Value, args []js.Value) any { done <- result{value: args[0]}; return nil })
	defer success.Release()
	failure := js.FuncOf(func(_ js.Value, args []js.Value) any {
		done <- result{err: fmt.Errorf("WebGPU request rejected: %v", args[0])}
		return nil
	})
	defer failure.Release()
	promise.Call("then", success, failure)
	r := <-done
	return r.value, r.err
}
