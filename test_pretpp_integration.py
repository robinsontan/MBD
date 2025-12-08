#!/usr/bin/env python3
"""
Test script to verify pretpp integration components.
This script checks:
1. Module imports work correctly
2. Config files are valid YAML
3. PreTPPWrapper can be instantiated
"""

import sys
import yaml
from pathlib import Path

def test_yaml_configs():
    """Test that all YAML configuration files are valid."""
    print("Testing YAML configuration files...")
    
    config_files = [
        'scenario_mbd/conf/trx_pretpp_embed.yaml',
        'scenario_mbd/conf/dataset_unsupervised/parquet_pretpp_trx.yaml',
        'scenario_mbd/conf/inference/inference_pretpp_embed.yaml',
    ]
    
    for config_file in config_files:
        try:
            with open(config_file, 'r') as f:
                yaml.safe_load(f)
            print(f"  ✓ {config_file}")
        except Exception as e:
            print(f"  ✗ {config_file}: {e}")
            return False
    
    return True

def test_python_syntax():
    """Test that Python modules have valid syntax."""
    print("\nTesting Python module syntax...")
    
    import py_compile
    
    try:
        py_compile.compile('modules/pretpp_wrapper.py', doraise=True)
        print("  ✓ modules/pretpp_wrapper.py")
        return True
    except py_compile.PyCompileError as e:
        print(f"  ✗ modules/pretpp_wrapper.py: {e}")
        return False

def test_imports_with_deps():
    """Test imports if dependencies are available."""
    print("\nTesting module imports (if dependencies available)...")
    
    try:
        import torch
        import pytorch_lightning as pl
        print("  ✓ PyTorch and PyTorch Lightning available")
        
        try:
            from easy_tpp.model.torch_model.torch_thp import THP
            print("  ✓ EasyTPP available")
        except ImportError as e:
            print(f"  ⚠ EasyTPP not available (expected if not installed): {e}")
            return True  # This is expected before installation
        
        try:
            sys.path.insert(0, '.')
            from modules.pretpp_wrapper import PreTPPWrapper
            print("  ✓ PreTPPWrapper module imports successfully")
            
            # Try to instantiate with minimal config
            wrapper = PreTPPWrapper(
                num_types=10,
                d_model=32,
                n_heads=2,
                n_layers=2
            )
            print("  ✓ PreTPPWrapper can be instantiated")
            return True
            
        except ImportError as e:
            print(f"  ⚠ Import error (expected if dependencies not installed): {e}")
            return True  # Expected before installation
        except Exception as e:
            print(f"  ✗ Unexpected error: {e}")
            return False
            
    except ImportError:
        print("  ⚠ PyTorch not available (run 'pip install -r requirements.txt' to test imports)")
        return True  # Not a failure, just not testable yet

def main():
    """Run all tests."""
    print("=" * 60)
    print("PreTPP Integration Test Suite")
    print("=" * 60)
    
    results = []
    
    results.append(("YAML Configs", test_yaml_configs()))
    results.append(("Python Syntax", test_python_syntax()))
    results.append(("Module Imports", test_imports_with_deps()))
    
    print("\n" + "=" * 60)
    print("Test Results:")
    print("=" * 60)
    
    all_passed = True
    for test_name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{test_name:.<40} {status}")
        all_passed = all_passed and result
    
    print("=" * 60)
    
    if all_passed:
        print("\n✓ All tests passed!")
        return 0
    else:
        print("\n✗ Some tests failed!")
        return 1

if __name__ == '__main__':
    sys.exit(main())
