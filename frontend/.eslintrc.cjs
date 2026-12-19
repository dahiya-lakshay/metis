module.exports = {
  root: true,
  env: { browser: true, es2020: true },
  extends: [
    'eslint:recommended',
    'plugin:@typescript-eslint/recommended',
    'plugin:react-hooks/recommended',
  ],
  ignorePatterns: ['dist', '.eslintrc.cjs'],
  parser: '@typescript-eslint/parser',
  plugins: ['react-refresh'],
  rules: {
    'react-refresh/only-export-components': ['warn', { allowConstantExport: true }],
    // `while (true)` is the idiomatic loop around ReadableStream reader.read().
    'no-constant-condition': ['error', { checkLoops: false }],
  },
  overrides: [
    {
      // Context modules intentionally export a provider together with its hook.
      files: ['src/contexts/*.tsx'],
      rules: { 'react-refresh/only-export-components': 'off' },
    },
  ],
};
