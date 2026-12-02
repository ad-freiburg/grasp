%start triple

%%

triple
    : subject predicate object '.'
    ;

subject
    : 'IRIREF'
    | 'BLANK_NODE_LABEL'
    ;

predicate
    : 'IRIREF'
    ;

object
    : 'IRIREF'
    | 'BLANK_NODE_LABEL'
    | literal
    ;

literal
    : 'STRING_LITERAL_QUOTE'
    | 'STRING_LITERAL_QUOTE' '^^' 'IRIREF'
    | 'STRING_LITERAL_QUOTE' 'LANGTAG'
    ;
