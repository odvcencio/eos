package main

import (
	"flag"
	"fmt"
	"os"
	"text/tabwriter"

	eosruntime "m31labs.dev/eos/runtime"
)

const backendsUsage = "eos backends [--json]"

func runBackends(args []string) error {
	fs := flag.NewFlagSet("backends", flag.ContinueOnError)
	fs.Usage = func() {
		fmt.Fprintln(fs.Output(), "usage: "+backendsUsage)
		fs.PrintDefaults()
	}
	jsonOut := fs.Bool("json", false, "write the backend capability reports as JSON")
	if err := fs.Parse(args); err != nil {
		if err == flag.ErrHelp {
			return nil
		}
		return err
	}
	if fs.NArg() != 0 {
		return fmt.Errorf("usage: %s", backendsUsage)
	}

	reports := eosruntime.ProbeBackendCapabilities()
	if *jsonOut {
		return writeJSON(os.Stdout, reports)
	}

	table := tabwriter.NewWriter(os.Stdout, 0, 0, 2, ' ', 0)
	if _, err := fmt.Fprintln(table, "BACKEND\tCOMPILED\tAVAILABLE\tMATMUL\tFAST BERT\tDECODER\tFALLBACK ONLY\tDEVICE\tNOTES"); err != nil {
		return err
	}
	for _, report := range reports {
		device := report.DeviceName
		if device == "" {
			device = "-"
		}
		if _, err := fmt.Fprintf(table, "%s\t%t\t%t\t%t\t%t\t%t\t%t\t%s\t%s\n",
			report.Backend, report.Compiled, report.Available, report.MatMulAccel, report.BERTFastAccel,
			report.DecoderAccel, report.FallbackOnly, device, report.Notes); err != nil {
			return err
		}
	}
	return table.Flush()
}
