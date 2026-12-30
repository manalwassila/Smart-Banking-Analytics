"""Validate the PBIP semantic model with the parsers shipped by Power BI Desktop."""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / "dashboard" / "Smart_Banking_Analytics_Project" / "Smart_Banking_Analytics.SemanticModel" / "definition"
DEFAULT_PBI_BIN = Path(r"C:\Program Files\Microsoft Power BI Desktop\bin")


POWERSHELL_VALIDATION = r'''
$ErrorActionPreference = 'Stop'
$tabularPath = Join-Path $env:SBA_POWERBI_BIN 'Microsoft.PowerBI.Tabular.dll'
$daxPath = Join-Path $env:SBA_POWERBI_BIN 'Microsoft.PowerBI.DAXParser.dll'
foreach ($path in @($tabularPath, $daxPath)) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        [Console]::Error.WriteLine("Power BI parser assembly not found: $path")
        exit 2
    }
}

try {
    $tabularAssembly = [Reflection.Assembly]::LoadFrom($tabularPath)
    $serializerType = $tabularAssembly.GetType('Microsoft.AnalysisServices.Tabular.TmdlSerializer', $true)
    $deserialize = $serializerType.GetMethod('DeserializeDatabaseFromFolder', [type[]]@([string]))
    $database = $deserialize.Invoke($null, [object[]]@($env:SBA_MODEL_FOLDER))
    $tableCount = $database.Model.Tables.Count
    $relationshipCount = $database.Model.Relationships.Count
    Write-Output "Microsoft TmdlSerializer: OK; tables=$tableCount; relationships=$relationshipCount"
    $tomValidation = $database.Model.Validate()
    if ($tomValidation.ContainsErrors) {
        foreach ($validationError in $tomValidation.Errors) {
            [Console]::Error.WriteLine("TOM validation: $validationError")
        }
        exit 1
    }
    Write-Output 'TOM metadata validation: OK'

    $columnKinds = @{}
    $metadataFailures = [System.Collections.Generic.List[string]]::new()
    foreach ($table in $database.Model.Tables) {
        foreach ($column in $table.Columns) {
            $kind = $column.GetType().Name
            if (-not $columnKinds.ContainsKey($kind)) { $columnKinds[$kind] = 0 }
            $columnKinds[$kind]++
            if ($kind -eq 'DataColumn' -and [string]::IsNullOrWhiteSpace([string]$column.SourceColumn)) {
                $metadataFailures.Add("DataColumn '$($table.Name)'.'$($column.Name)' is missing sourceColumn")
            }
            if ($kind -eq 'CalculatedColumn' -and $column.GetType().GetProperty('SourceColumn')) {
                $metadataFailures.Add("CalculatedColumn '$($table.Name)'.'$($column.Name)' unexpectedly exposes sourceColumn")
            }
            if ($kind -eq 'CalculatedTableColumn') {
                if ([string]::IsNullOrWhiteSpace([string]$column.SourceColumn)) {
                    $metadataFailures.Add("CalculatedTableColumn '$($table.Name)'.'$($column.Name)' is missing sourceColumn")
                }
                if ($table.Name -like 'S6 *') {
                    # TMDL uses bracketed sourceColumn identifiers (for example
                    # [accuracy]); TOM exposes that serialized form unchanged.
                    $sourceName = [string]$column.SourceColumn
                    if ($sourceName.StartsWith('[') -and $sourceName.EndsWith(']')) {
                        $sourceName = $sourceName.Substring(1, $sourceName.Length - 2)
                    }
                    if ($sourceName -cne [string]$column.Name) {
                        $metadataFailures.Add("CalculatedTableColumn '$($table.Name)'.'$($column.Name)' maps to invalid sourceColumn '$([string]$column.SourceColumn)'")
                    }
                }
            }
            if ($kind -notin @('DataColumn', 'CalculatedColumn', 'CalculatedTableColumn')) {
                $metadataFailures.Add("Unexpected TOM column type '$kind' on '$($table.Name)'.'$($column.Name)'")
            }
        }
    }
    if ($metadataFailures.Count) {
        $metadataFailures | ForEach-Object { [Console]::Error.WriteLine($_) }
        exit 1
    }
    if ($env:SBA_MODEL_PROFILE -ne 'uci') {
        $calculatedTableNames = @('S6 Model Comparison Validation', 'S6 Calibration Validation', 'S6 SHAP Global')
        foreach ($name in $calculatedTableNames) {
            $table = $database.Model.Tables.Find($name)
            if (-not $table) { throw "Required calculated table '$name' is missing" }
            if ($table.Partitions.Count -ne 1 -or $table.Partitions[0].Source.GetType().Name -ne 'CalculatedPartitionSource') {
                throw "Table '$name' must have exactly one CalculatedPartitionSource partition"
            }
            foreach ($column in $table.Columns) {
                $sourceName = [string]$column.SourceColumn
                if ($sourceName.StartsWith('[') -and $sourceName.EndsWith(']')) {
                    $sourceName = $sourceName.Substring(1, $sourceName.Length - 2)
                }
                if ($sourceName -cne [string]$column.Name) {
                    throw "Calculated table column '$name'.'$($column.Name)' has mismatched sourceColumn '$($column.SourceColumn)'"
                }
            }
        }
    }
    $kindSummary = ($columnKinds.GetEnumerator() | Sort-Object Name | ForEach-Object { "$($_.Name)=$($_.Value)" }) -join '; '
    Write-Output "TOM column metadata: OK; $kindSummary"
    $activeRelationships = @($database.Model.Relationships | Where-Object IsActive)
    $inactiveRelationships = $database.Model.Relationships.Count - $activeRelationships.Count
    $bidirectional = @($activeRelationships | Where-Object { $_.CrossFilteringBehavior.ToString() -eq 'BothDirections' }).Count
    $manyToMany = @($database.Model.Relationships | Where-Object { $_.FromCardinality.ToString() -eq 'Many' -and $_.ToCardinality.ToString() -eq 'Many' }).Count
    Write-Output "TOM relationships: active=$($activeRelationships.Count); inactive=$inactiveRelationships; bidirectional=$bidirectional; many-to-many=$manyToMany"
} catch {
    $errorInfo = $_.Exception.GetBaseException()
    $location = ''
    if ($errorInfo.Document) { $location = " Document '$($errorInfo.Document)', line $($errorInfo.Line)." }
    [Console]::Error.WriteLine("Microsoft TmdlSerializer failed: $($errorInfo.Message)$location")
    exit 1
}

try {
    $daxAssembly = [Reflection.Assembly]::LoadFrom($daxPath)
    $getDaxType = { param($name) $daxAssembly.GetType("Microsoft.PowerBI.DAXParser.$name", $true) }
    function New-ParserList([string]$name) {
        $itemType = & $getDaxType $name
        $listType = [System.Collections.Generic.List``1].MakeGenericType([type[]]@($itemType))
        $instance = [Activator]::CreateInstance($listType)
        return ,$instance
    }

    $matchSetArgs = New-Object 'object[]' 5
    $matchSetArgs[0] = New-ParserList 'DAXTable'
    $matchSetArgs[1] = New-ParserList 'DAXColumn'
    $matchSetArgs[2] = New-ParserList 'DAXMeasure'
    $matchSetArgs[3] = New-ParserList 'DAXFunction'
    $matchSetArgs[4] = [System.Collections.Generic.HashSet[string]]::new()
    $matchSetType = & $getDaxType 'DAXMatchObjectSet'
    $matchSet = $matchSetType.GetConstructors()[0].Invoke($matchSetArgs)
    $contextArgs = New-Object 'object[]' 1
    $contextArgs[0] = $matchSet
    $context = [Activator]::CreateInstance((& $getDaxType 'DAXContext'), $contextArgs)
    $parserType = & $getDaxType 'DAXParser'
    $parseExpression = $parserType.GetMethods([Reflection.BindingFlags]'Public,Static') |
        Where-Object { $_.Name -eq 'TryGetExpressionTree' -and $_.GetParameters().Count -eq 3 } |
        Select-Object -First 1
    $expressionCount = 0
    $failures = [System.Collections.Generic.List[string]]::new()

    foreach ($table in $database.Model.Tables) {
        foreach ($measure in $table.Measures) {
            if ($measure.Expression) {
                $expressionCount++
                try {
                    $arguments = [object[]]@([string]$measure.Expression, $context, $null)
                    if (-not $parseExpression.Invoke($null, $arguments)) { $failures.Add("measure '$($table.Name)'.'$($measure.Name)'") }
                } catch { $failures.Add("measure '$($table.Name)'.'$($measure.Name)': $($_.Exception.GetBaseException().Message)") }
            }
        }
        foreach ($column in $table.Columns) {
            if ($column.GetType().Name -eq 'CalculatedColumn' -and $column.Expression) {
                $expressionCount++
                try {
                    $arguments = [object[]]@([string]$column.Expression, $context, $null)
                    if (-not $parseExpression.Invoke($null, $arguments)) { $failures.Add("calculated column '$($table.Name)'.'$($column.Name)'") }
                } catch { $failures.Add("calculated column '$($table.Name)'.'$($column.Name)': $($_.Exception.GetBaseException().Message)") }
            }
        }
        foreach ($partition in $table.Partitions) {
            if ($partition.Source.GetType().Name -eq 'CalculatedPartitionSource' -and $partition.Source.Expression) {
                $expressionCount++
                try {
                    $arguments = [object[]]@([string]$partition.Source.Expression, $context, $null)
                    if (-not $parseExpression.Invoke($null, $arguments)) { $failures.Add("calculated partition '$($table.Name)'.'$($partition.Name)'") }
                } catch { $failures.Add("calculated partition '$($table.Name)'.'$($partition.Name)': $($_.Exception.GetBaseException().Message)") }
            }
        }
    }
    if ($failures.Count) {
        $failures | ForEach-Object { [Console]::Error.WriteLine($_) }
        [Console]::Error.WriteLine("Microsoft DAX parser: $($failures.Count) failure(s) in $expressionCount expressions.")
        exit 1
    }
    Write-Output "Microsoft DAX parser: OK; expressions=$expressionCount"
} catch {
    [Console]::Error.WriteLine("Microsoft DAX parser failed: $($_.Exception.GetBaseException().Message)")
    exit 1
}
'''


def validate(model_folder: Path, powerbi_bin: Path) -> subprocess.CompletedProcess[str]:
    powershell = shutil.which("powershell.exe") or shutil.which("powershell")
    if not powershell:
        raise RuntimeError("Windows PowerShell is unavailable; Microsoft Desktop parsers cannot be invoked.")
    env = os.environ.copy()
    env["SBA_MODEL_FOLDER"] = str(model_folder.resolve())
    env["SBA_POWERBI_BIN"] = str(powerbi_bin.resolve())
    env["SBA_MODEL_PROFILE"] = "uci" if "uci" in str(model_folder).lower() else "synthetic"
    return subprocess.run(
        [powershell, "-NoProfile", "-Command", POWERSHELL_VALIDATION],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-folder", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--powerbi-bin", type=Path, default=DEFAULT_PBI_BIN)
    args = parser.parse_args()
    result = validate(args.model_folder, args.powerbi_bin)
    if result.stdout:
        print(result.stdout, end="")
    if result.stderr:
        print(result.stderr, end="", file=sys.stderr)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
